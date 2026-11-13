//! Version-chain object naming shared by the catalog and index planes.
//!
//! A version chain is an append-only set of immutable JSON objects under one
//! prefix, one per version, named `{u64::MAX - version:020}.json` (Lance V2's
//! naming): lexicographic order is version order reversed, so the first key
//! of an ascending listing is the newest version. Committing is atomically
//! creating the next version object — no overwrite CAS anywhere.
//!
//! The math lives here because two planes commit this way and neither may
//! depend on the other: the catalog keeps one chain per tenant, the index
//! plane one chain per published index.

/// Object key of one version under `prefix`. Versions start at 1 (the
/// genesis); version 0 does not exist and yields `None`.
#[must_use]
pub fn version_object_key(prefix: &str, version: u64) -> Option<String> {
    if version == 0 {
        return None;
    }
    Some(format!("{prefix}{:020}.json", u64::MAX - version))
}

/// Rebuild the version number of a chain key under `prefix`. Only direct
/// 20-digit names decode; anything else a listing picked up is not a chain
/// version. The encoding of version 0 (`u64::MAX` itself) is rejected.
#[must_use]
pub fn parse_version_object(prefix: &str, key: &str) -> Option<u64> {
    let name = key.strip_prefix(prefix)?;
    let encoded = name.strip_suffix(".json")?;
    if encoded.len() != 20 || !encoded.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let encoded: u64 = encoded.parse().ok()?;
    (encoded != u64::MAX).then_some(u64::MAX - encoded)
}

/// The newest version among well-formed chain keys under `prefix`, or `None`
/// when the listing holds no chain version. Order-independent, so it works
/// on every backend regardless of listing order.
#[must_use]
pub fn head_from_keys(prefix: &str, keys: &[String]) -> Option<u64> {
    keys.iter()
        .filter_map(|key| parse_version_object(prefix, key))
        .max()
}

#[cfg(test)]
mod tests {
    use super::*;

    const PREFIX: &str = "chain/versions/";

    #[test]
    fn keys_count_down_from_u64_max() {
        // Hand-derived: version 1 encodes to u64::MAX - 1, 20 digits wide.
        assert_eq!(
            version_object_key(PREFIX, 1).unwrap(),
            "chain/versions/18446744073709551614.json"
        );
        assert_eq!(
            version_object_key(PREFIX, 2).unwrap(),
            "chain/versions/18446744073709551613.json"
        );
        assert_eq!(version_object_key(PREFIX, 0), None);
    }

    #[test]
    fn ascending_keys_are_descending_versions() {
        let mut keys = [
            version_object_key(PREFIX, 1).unwrap(),
            version_object_key(PREFIX, 9).unwrap(),
            version_object_key(PREFIX, 10).unwrap(),
        ];
        keys.sort();
        let versions: Vec<u64> = keys
            .iter()
            .filter_map(|key| parse_version_object(PREFIX, key))
            .collect();
        assert_eq!(versions, vec![10, 9, 1]);
    }

    #[test]
    fn parsing_rejects_non_chain_keys() {
        let key = version_object_key(PREFIX, 42).unwrap();
        assert_eq!(parse_version_object(PREFIX, &key), Some(42));

        assert_eq!(
            parse_version_object(PREFIX, "chain/versions/18446744073709551615.json"),
            None,
            "encoded u64::MAX is version 0, which no chain contains"
        );
        // A key under a different prefix is not this chain's version, even
        // when its name is well-formed.
        assert_eq!(
            parse_version_object(PREFIX, "other/versions/18446744073709551614.json"),
            None
        );
        for rejected in [
            "chain/versions/1844674407370955161.json",
            "chain/versions/184467440737095516140.json",
            "chain/versions/1844674407370955161x.json",
            "chain/versions/current.json",
        ] {
            assert_eq!(parse_version_object(PREFIX, rejected), None, "{rejected}");
        }
    }

    #[test]
    fn head_picks_the_highest_version_regardless_of_order() {
        let keys = vec![
            version_object_key(PREFIX, 3).unwrap(),
            "chain/versions/junk.json".to_owned(),
            version_object_key(PREFIX, 7).unwrap(),
            version_object_key(PREFIX, 5).unwrap(),
        ];
        assert_eq!(head_from_keys(PREFIX, &keys), Some(7));
        assert_eq!(
            head_from_keys(PREFIX, &["unrelated/key.json".to_owned()]),
            None
        );
        assert_eq!(head_from_keys(PREFIX, &[]), None);
    }
}
