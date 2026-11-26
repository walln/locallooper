const MIN_NGRAM: usize = 4;
const RECENT_MIN_NGRAM: usize = 5;
const RECENT_WINDOW: usize = 32;
const MAX_NGRAM: usize = 8;
const MIN_DRAFT_LEN: usize = 3;

/// Find a verbatim continuation in `history` matching the longest recent suffix (`4..=8` tokens).
pub fn propose_prompt_lookup(history: &[u32], k_max: usize) -> Option<Vec<u32>> {
    let len = history.len();
    if k_max < MIN_DRAFT_LEN || len < MIN_NGRAM + MIN_DRAFT_LEN {
        return None;
    }
    let max_n = MAX_NGRAM.min(len - MIN_DRAFT_LEN);
    let last_tok = history[len - 1];

    for n in (MIN_NGRAM..=max_n).rev() {
        let needle = &history[len - n..len];
        let min_distance = if n < RECENT_MIN_NGRAM {
            RECENT_WINDOW
        } else {
            MIN_DRAFT_LEN
        };
        if len < n + min_distance {
            continue;
        }
        let mut end_idx = len - min_distance;
        while end_idx >= n {
            if history[end_idx - 1] == last_tok && history[end_idx - n..end_idx] == *needle {
                let avail = len - end_idx;
                let take = k_max.min(avail);
                return Some(history[end_idx..end_idx + take].to_vec());
            }
            end_idx -= 1;
        }
    }
    None
}
