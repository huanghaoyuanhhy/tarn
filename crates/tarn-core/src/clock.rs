//! The one wall-clock read every durable record stamps.

/// Seconds since the Unix epoch, saturating at 0 before the epoch instead of
/// panicking: a clock set before 1970 degrades record timestamps, it does not
/// take the service down.
#[must_use]
pub fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or_default()
}
