//! Batches raw transaction decode + EC recovery for high-throughput RPC ingestion.
//!
//! Under high RPC load, concurrent `eth_sendRawTransaction` calls each need to decode the
//! transaction envelope and recover the signer via secp256k1 ecrecover. Without batching,
//! each call does this CPU-bound work independently on the async runtime.
//!
//! This batcher collects concurrent requests and processes them in parallel using rayon,
//! matching the pattern already used by the network layer for P2P transaction recovery
//! (see `crates/net/network/src/transactions/mod.rs`).

use alloy_primitives::Bytes;
use pin_project::pin_project;
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use reth_primitives_traits::{Recovered, SignedTransaction};
use reth_rpc_eth_types::{utils::recover_raw_transaction, EthApiError};
use reth_tasks::pool::BlockingTaskPool;
use std::{
    fmt,
    future::Future,
    pin::Pin,
    task::{ready, Context, Poll},
};
use tokio::sync::{mpsc, oneshot};

/// A request to decode and recover the signer from a raw RLP-encoded transaction.
pub struct RawTxRecoveryRequest<T> {
    raw_tx: Bytes,
    response_tx: oneshot::Sender<Result<(Bytes, Recovered<T>), EthApiError>>,
}

impl<T> fmt::Debug for RawTxRecoveryRequest<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RawTxRecoveryRequest")
            .field("raw_tx_len", &self.raw_tx.len())
            .finish()
    }
}

impl<T> RawTxRecoveryRequest<T> {
    /// Creates a new recovery request.
    pub fn new(
        raw_tx: Bytes,
        response_tx: oneshot::Sender<Result<(Bytes, Recovered<T>), EthApiError>>,
    ) -> Self {
        Self { raw_tx, response_tx }
    }
}

/// Batches raw transaction submissions and parallelizes decode + EC recovery via rayon.
///
/// Modeled after [`reth_transaction_pool::BatchTxProcessor`] but operates one step earlier
/// in the pipeline: it processes raw bytes before pool insertion, rather than
/// already-recovered transactions.
#[pin_project]
pub struct RawTxRecoveryBatcher<T: SignedTransaction + Send + 'static> {
    pool: BlockingTaskPool,
    max_batch_size: usize,
    buf: Vec<RawTxRecoveryRequest<T>>,
    #[pin]
    request_rx: mpsc::UnboundedReceiver<RawTxRecoveryRequest<T>>,
}

impl<T> fmt::Debug for RawTxRecoveryBatcher<T>
where
    T: SignedTransaction + Send + 'static,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RawTxRecoveryBatcher")
            .field("max_batch_size", &self.max_batch_size)
            .field("buf_len", &self.buf.len())
            .finish()
    }
}

impl<T> RawTxRecoveryBatcher<T>
where
    T: SignedTransaction + Send + Sync + 'static,
{
    /// Creates a new batcher and its submission channel.
    ///
    /// `pool` should be the node's dedicated CPU-bound [`BlockingTaskPool`] so that
    /// recovery work runs on the rayon threadpool rather than Tokio's blocking pool.
    pub fn new(
        pool: BlockingTaskPool,
        max_batch_size: usize,
    ) -> (Self, mpsc::UnboundedSender<RawTxRecoveryRequest<T>>) {
        let (tx, rx) = mpsc::unbounded_channel();
        let batcher = Self { pool, max_batch_size, buf: Vec::with_capacity(1), request_rx: rx };
        (batcher, tx)
    }

    fn process_single(req: RawTxRecoveryRequest<T>) {
        let result =
            recover_raw_transaction::<T>(&req.raw_tx).map(|recovered| (req.raw_tx, recovered));
        let _ = req.response_tx.send(result);
    }

    fn process_batch(batch: Vec<RawTxRecoveryRequest<T>>) {
        batch.into_par_iter().for_each(|req| {
            let result = recover_raw_transaction::<T>(&req.raw_tx)
                .map(|recovered| (req.raw_tx, recovered));
            let _ = req.response_tx.send(result);
        });
    }
}

impl<T> Future for RawTxRecoveryBatcher<T>
where
    T: SignedTransaction + Send + Sync + 'static,
{
    type Output = ();

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut this = self.project();

        loop {
            ready!(this.request_rx.poll_recv_many(cx, this.buf, *this.max_batch_size));

            if !this.buf.is_empty() {
                let batch = std::mem::take(this.buf);

                let _ = this.pool.spawn(move || {
                    if batch.len() == 1 {
                        Self::process_single(batch.into_iter().next().expect("batch is not empty"));
                    } else {
                        Self::process_batch(batch);
                    }
                });

                this.buf.reserve(1);
                continue;
            }

            return Poll::Pending;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloy_primitives::hex;
    use reth_ethereum_primitives::PooledTransaction;
    use std::time::Duration;
    use tokio::time::timeout;

    fn test_pool() -> BlockingTaskPool {
        BlockingTaskPool::build().expect("failed to build test pool")
    }

    #[tokio::test]
    async fn single_valid_tx_recovers() {
        let (batcher, sender) = RawTxRecoveryBatcher::<PooledTransaction>::new(test_pool(), 256);
        let _handle = tokio::spawn(batcher);

        // https://etherscan.io/tx/0xa694b71e6c128a2ed8e2e0f6770bddbe52e3bb8f10e8472f9a79ab81497a8b5d
        let raw = Bytes::from(hex!(
            "02f871018303579880850555633d1b82520894eee27662c2b8eba3cd936a23f039f3189633e4c887ad591c62bdaeb180c080a07ea72c68abfb8fca1bd964f0f99132ed9280261bdca3e549546c0205e800f7d0a05b4ef3039e9c9b9babc179a1878fb825b5aaf5aed2fa8744854150157b08d6f3"
        ));

        let (tx, rx) = oneshot::channel();
        sender.send(RawTxRecoveryRequest::new(raw.clone(), tx)).expect("send failed");

        let result = timeout(Duration::from_secs(2), rx)
            .await
            .expect("timed out")
            .expect("channel closed")
            .expect("recovery failed");

        assert_eq!(result.0, raw);
        assert!(!result.1.tx_hash().is_zero());
    }

    #[tokio::test]
    async fn invalid_tx_returns_error() {
        let (batcher, sender) = RawTxRecoveryBatcher::<PooledTransaction>::new(test_pool(), 256);
        let _handle = tokio::spawn(batcher);

        let (tx, rx) = oneshot::channel();
        sender
            .send(RawTxRecoveryRequest::new(Bytes::from_static(b"garbage"), tx))
            .expect("send failed");

        let result = timeout(Duration::from_secs(2), rx)
            .await
            .expect("timed out")
            .expect("channel closed");

        assert!(result.is_err());
        _handle.abort();
    }

    #[tokio::test]
    async fn empty_tx_returns_error() {
        let (batcher, sender) = RawTxRecoveryBatcher::<PooledTransaction>::new(test_pool(), 256);
        let handle = tokio::spawn(batcher);

        let (tx, rx) = oneshot::channel();
        sender.send(RawTxRecoveryRequest::new(Bytes::new(), tx)).expect("send failed");

        let result = timeout(Duration::from_secs(2), rx)
            .await
            .expect("timed out")
            .expect("channel closed");

        assert!(result.is_err());
        handle.abort();
    }

    #[tokio::test]
    async fn batch_recovery_all_succeed() {
        let (batcher, sender) = RawTxRecoveryBatcher::<PooledTransaction>::new(test_pool(), 256);
        let handle = tokio::spawn(batcher);

        let raw = Bytes::from(hex!(
            "02f871018303579880850555633d1b82520894eee27662c2b8eba3cd936a23f039f3189633e4c887ad591c62bdaeb180c080a07ea72c68abfb8fca1bd964f0f99132ed9280261bdca3e549546c0205e800f7d0a05b4ef3039e9c9b9babc179a1878fb825b5aaf5aed2fa8744854150157b08d6f3"
        ));

        let mut receivers = Vec::new();
        for _ in 0..10 {
            let (tx, rx) = oneshot::channel();
            sender.send(RawTxRecoveryRequest::new(raw.clone(), tx)).expect("send failed");
            receivers.push(rx);
        }

        for rx in receivers {
            let result = timeout(Duration::from_secs(2), rx)
                .await
                .expect("timed out")
                .expect("channel closed")
                .expect("recovery failed");
            assert!(!result.1.tx_hash().is_zero());
        }

        handle.abort();
    }
}
