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
use metrics::{Counter, Gauge, Histogram};
use pin_project::pin_project;
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use reth_metrics::Metrics;
use reth_primitives_traits::{Recovered, SignedTransaction};
use reth_rpc_eth_types::{utils::recover_raw_transaction, EthApiError};
use reth_tasks::pool::BlockingTaskPool;
use std::{
    fmt,
    future::Future,
    pin::Pin,
    task::{Context, Poll},
    time::{Duration, Instant},
};
use tokio::sync::{mpsc, oneshot};
use tokio::time::{sleep, Sleep};

/// Default upper bound for queued raw recovery requests, expressed as a multiple of
/// `max_batch_size`.
const RAW_TX_RECOVERY_QUEUE_BATCH_MULTIPLIER: usize = 4;

/// Short delay used to let concurrent RPC submissions coalesce into a real micro-batch.
const RAW_TX_RECOVERY_BATCH_LINGER: Duration = Duration::from_micros(500);

/// Metrics for raw transaction recovery batching.
#[derive(Clone, Metrics)]
#[metrics(scope = "rpc.eth.raw_tx_recovery")]
struct RawTxRecoveryMetrics {
    /// Current number of requests waiting in the raw recovery queue.
    queue_depth: Gauge,
    /// Number of raw recovery requests received by the batcher.
    requests_total: Counter,
    /// Number of recovery batches submitted to the blocking task pool.
    batches_total: Counter,
    /// Number of raw transactions recovered successfully.
    recovered_total: Counter,
    /// Number of raw transactions that failed decode or recovery.
    recovery_errors_total: Counter,
    /// Number of raw transactions per recovery batch.
    batch_size: Histogram,
    /// Time a raw transaction waited in the queue before recovery started.
    queue_wait_duration_seconds: Histogram,
    /// Wall-clock time spent recovering a raw transaction batch.
    recovery_duration_seconds: Histogram,
}

/// A request to decode and recover the signer from a raw RLP-encoded transaction.
pub struct RawTxRecoveryRequest<T> {
    raw_tx: Bytes,
    queued_at: Instant,
    response_tx: oneshot::Sender<Result<(Bytes, Recovered<T>), EthApiError>>,
}

impl<T> fmt::Debug for RawTxRecoveryRequest<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RawTxRecoveryRequest").field("raw_tx_len", &self.raw_tx.len()).finish()
    }
}

impl<T> RawTxRecoveryRequest<T> {
    /// Creates a new recovery request.
    pub fn new(
        raw_tx: Bytes,
        response_tx: oneshot::Sender<Result<(Bytes, Recovered<T>), EthApiError>>,
    ) -> Self {
        Self { raw_tx, queued_at: Instant::now(), response_tx }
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
    metrics: RawTxRecoveryMetrics,
    max_batch_size: usize,
    batch_linger: Duration,
    buf: Vec<RawTxRecoveryRequest<T>>,
    flush_sleep: Option<Pin<Box<Sleep>>>,
    #[pin]
    request_rx: mpsc::Receiver<RawTxRecoveryRequest<T>>,
}

impl<T> fmt::Debug for RawTxRecoveryBatcher<T>
where
    T: SignedTransaction + Send + 'static,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RawTxRecoveryBatcher")
            .field("max_batch_size", &self.max_batch_size)
            .field("batch_linger", &self.batch_linger)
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
    ) -> (Self, mpsc::Sender<RawTxRecoveryRequest<T>>) {
        let max_batch_size = max_batch_size.max(1);
        let queue_capacity =
            max_batch_size.saturating_mul(RAW_TX_RECOVERY_QUEUE_BATCH_MULTIPLIER).max(1);
        let (tx, rx) = mpsc::channel(queue_capacity);
        let batcher = Self {
            pool,
            metrics: RawTxRecoveryMetrics::default(),
            max_batch_size,
            batch_linger: RAW_TX_RECOVERY_BATCH_LINGER,
            buf: Vec::with_capacity(1),
            flush_sleep: None,
            request_rx: rx,
        };
        (batcher, tx)
    }

    fn process_single(req: RawTxRecoveryRequest<T>, metrics: &RawTxRecoveryMetrics) {
        metrics.queue_wait_duration_seconds.record(req.queued_at.elapsed());
        let result =
            recover_raw_transaction::<T>(&req.raw_tx).map(|recovered| (req.raw_tx, recovered));
        if result.is_ok() {
            metrics.recovered_total.increment(1);
        } else {
            metrics.recovery_errors_total.increment(1);
        }
        let _ = req.response_tx.send(result);
    }

    fn process_batch(batch: Vec<RawTxRecoveryRequest<T>>, metrics: RawTxRecoveryMetrics) {
        batch.into_par_iter().for_each(|req| {
            metrics.queue_wait_duration_seconds.record(req.queued_at.elapsed());
            let result =
                recover_raw_transaction::<T>(&req.raw_tx).map(|recovered| (req.raw_tx, recovered));
            if result.is_ok() {
                metrics.recovered_total.increment(1);
            } else {
                metrics.recovery_errors_total.increment(1);
            }
            let _ = req.response_tx.send(result);
        });
    }

    fn spawn_batch(
        pool: &BlockingTaskPool,
        batch: Vec<RawTxRecoveryRequest<T>>,
        metrics: RawTxRecoveryMetrics,
    ) {
        let _ = pool.spawn(move || {
            let started_at = Instant::now();
            let batch_len = batch.len();
            metrics.batches_total.increment(1);
            metrics.batch_size.record(batch_len as f64);

            if batch_len == 1 {
                Self::process_single(
                    batch.into_iter().next().expect("batch is not empty"),
                    &metrics,
                );
            } else {
                Self::process_batch(batch, metrics.clone());
            }

            metrics.recovery_duration_seconds.record(started_at.elapsed());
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
            let mut channel_closed = false;

            while this.buf.len() < *this.max_batch_size {
                match this.request_rx.as_mut().poll_recv(cx) {
                    Poll::Ready(Some(req)) => {
                        this.metrics.requests_total.increment(1);
                        this.buf.push(req);
                    }
                    Poll::Ready(None) => {
                        channel_closed = true;
                        break;
                    }
                    Poll::Pending => break,
                }
            }

            if !this.buf.is_empty() {
                let should_flush = this.buf.len() >= *this.max_batch_size
                    || channel_closed
                    || this.batch_linger.is_zero()
                    || match this.flush_sleep.as_mut() {
                        Some(sleep) => sleep.as_mut().poll(cx).is_ready(),
                        None => {
                            let mut sleep = Box::pin(sleep(*this.batch_linger));
                            let is_ready = sleep.as_mut().poll(cx).is_ready();
                            *this.flush_sleep = Some(sleep);
                            is_ready
                        }
                    };

                if should_flush {
                    let batch = std::mem::take(this.buf);
                    *this.flush_sleep = None;
                    this.metrics.queue_depth.set((this.request_rx.len() + this.buf.len()) as f64);
                    Self::spawn_batch(this.pool, batch, this.metrics.clone());
                    this.buf.reserve(1);
                    continue;
                }
            }

            if channel_closed {
                return Poll::Ready(());
            }

            this.metrics.queue_depth.set((this.request_rx.len() + this.buf.len()) as f64);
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
        sender.send(RawTxRecoveryRequest::new(raw.clone(), tx)).await.expect("send failed");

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
            .await
            .expect("send failed");

        let result =
            timeout(Duration::from_secs(2), rx).await.expect("timed out").expect("channel closed");

        assert!(result.is_err());
        _handle.abort();
    }

    #[tokio::test]
    async fn empty_tx_returns_error() {
        let (batcher, sender) = RawTxRecoveryBatcher::<PooledTransaction>::new(test_pool(), 256);
        let handle = tokio::spawn(batcher);

        let (tx, rx) = oneshot::channel();
        sender.send(RawTxRecoveryRequest::new(Bytes::new(), tx)).await.expect("send failed");

        let result =
            timeout(Duration::from_secs(2), rx).await.expect("timed out").expect("channel closed");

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
            sender.send(RawTxRecoveryRequest::new(raw.clone(), tx)).await.expect("send failed");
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
