const SAM_NONE: u32 = u32::MAX;
const SAM_INITIAL_SLOTS: usize = 1024;

/// Longest recent suffix match reported by `LookupIndex`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LookupMatch {
    pub length: u32,
    pub end: u32,
}

#[derive(Clone, Copy)]
struct SamState {
    length: u32,
    link: u32,
    edges: u32,
    recent: u32,
}

#[derive(Clone, Copy)]
struct SamEdge {
    from: u32,
    token: u32,
    to: u32,
    next: u32,
}

/// Online suffix automaton indexing prompt and generated tokens for O(1)-amortized longest-suffix lookup.
pub struct LookupIndex {
    tokens: Vec<u32>,
    states: Vec<SamState>,
    edges: Vec<SamEdge>,
    slots: Vec<u32>,
    last: u32,
    capped: u32,
    last_match: LookupMatch,
}

impl LookupIndex {
    pub const MIN_MATCH: u32 = 3;
    pub const LONGEST_MATCH: u32 = 64;

    /// Create an empty suffix automaton.
    pub fn new() -> Self {
        Self {
            tokens: Vec::new(),
            states: vec![SamState {
                length: 0,
                link: SAM_NONE,
                edges: SAM_NONE,
                recent: 0,
            }],
            edges: Vec::new(),
            slots: vec![0; SAM_INITIAL_SLOTS],
            last: 0,
            capped: 0,
            last_match: LookupMatch::default(),
        }
    }

    /// Append a slice of tokens to the suffix automaton.
    pub fn append(&mut self, tokens: &[u32]) {
        self.tokens.reserve(tokens.len());
        for &tok in tokens {
            self.push(tok);
        }
    }

    /// Append one token and update the active longest-suffix match.
    pub fn push(&mut self, token: u32) {
        let position = self.tokens.len() as u32;
        self.tokens.push(token);
        let current = self.states.len() as u32;
        let cur_len = self.states[self.last as usize].length + 1;
        self.states.push(SamState {
            length: cur_len,
            link: 0,
            edges: SAM_NONE,
            recent: position,
        });

        let mut state = self.last;
        while state != SAM_NONE && self.find_edge(state, token) == SAM_NONE {
            self.connect(state, token, current);
            state = self.states[state as usize].link;
        }

        if state != SAM_NONE {
            let e_idx = self.find_edge(state, token);
            let next = self.edges[e_idx as usize].to;
            if self.states[state as usize].length + 1 == self.states[next as usize].length {
                self.states[current as usize].link = next;
            } else {
                let clone = self.states.len() as u32;
                let clone_len = self.states[state as usize].length + 1;
                let next_link = self.states[next as usize].link;
                let next_recent = self.states[next as usize].recent;
                self.states.push(SamState {
                    length: clone_len,
                    link: next_link,
                    edges: SAM_NONE,
                    recent: next_recent,
                });
                let mut edge = self.states[next as usize].edges;
                while edge != SAM_NONE {
                    let e = self.edges[edge as usize];
                    self.connect(clone, e.token, e.to);
                    edge = e.next;
                }
                while state != SAM_NONE {
                    let found = self.find_edge(state, token);
                    if found == SAM_NONE || self.edges[found as usize].to != next {
                        break;
                    }
                    self.edges[found as usize].to = clone;
                    state = self.states[state as usize].link;
                }
                self.states[next as usize].link = clone;
                self.states[current as usize].link = clone;
            }
        }
        self.last = current;

        if position < Self::LONGEST_MATCH {
            self.capped = current;
        } else {
            let mut held = self.capped;
            loop {
                let link = self.states[held as usize].link;
                if link == SAM_NONE || self.states[link as usize].length < Self::LONGEST_MATCH {
                    break;
                }
                held = link;
            }
            let link = self.states[held as usize].link;
            if link != SAM_NONE && self.states[link as usize].length == Self::LONGEST_MATCH - 1 {
                held = link;
            }
            let next_edge = self.find_edge(held, token);
            self.capped = self.edges[next_edge as usize].to;
        }

        let repeated = self.states[current as usize].link;
        let length = if repeated != SAM_NONE {
            self.states[repeated as usize].length
        } else {
            0
        };
        self.last_match = if length < Self::MIN_MATCH {
            LookupMatch::default()
        } else {
            let src = if length > Self::LONGEST_MATCH {
                self.capped
            } else {
                repeated
            };
            LookupMatch {
                length: length.min(Self::LONGEST_MATCH),
                end: self.states[src as usize].recent,
            }
        };

        let mut upd = self.capped;
        while upd != SAM_NONE && self.states[upd as usize].length >= Self::MIN_MATCH {
            self.states[upd as usize].recent = position;
            upd = self.states[upd as usize].link;
        }
    }

    /// Return the most recent suffix match metadata.
    pub fn last_match(&self) -> LookupMatch {
        self.last_match
    }

    /// Return up to `count` continuation tokens immediately following the matched earlier occurrence.
    pub fn proposals(&self, count: usize) -> &[u32] {
        if self.last_match.length == 0 {
            return &[];
        }
        let begin = (self.last_match.end as usize) + 1;
        if begin >= self.tokens.len() {
            return &[];
        }
        let avail = (self.tokens.len() - begin).min(count);
        &self.tokens[begin..begin + avail]
    }

    #[inline]
    fn slot_hash(from: u32, token: u32) -> u64 {
        let mut key = ((from as u64) << 32) | (token as u64);
        key = (key ^ (key >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        key = (key ^ (key >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        key ^ (key >> 31)
    }

    fn find_edge(&self, state: u32, token: u32) -> u32 {
        let mask = (self.slots.len() - 1) as u64;
        let mut slot = (Self::slot_hash(state, token) & mask) as usize;
        loop {
            let entry = self.slots[slot];
            if entry == 0 {
                return SAM_NONE;
            }
            let e = self.edges[(entry - 1) as usize];
            if e.from == state && e.token == token {
                return entry - 1;
            }
            slot = (slot + 1) & (mask as usize);
        }
    }

    fn place_edge(&mut self, edge_idx: u32) {
        let e = self.edges[edge_idx as usize];
        let mask = (self.slots.len() - 1) as u64;
        let mut slot = (Self::slot_hash(e.from, e.token) & mask) as usize;
        while self.slots[slot] != 0 {
            slot = (slot + 1) & (mask as usize);
        }
        self.slots[slot] = edge_idx + 1;
    }

    fn connect(&mut self, from: u32, token: u32, to: u32) {
        let edge_idx = self.edges.len() as u32;
        let next = self.states[from as usize].edges;
        self.edges.push(SamEdge {
            from,
            token,
            to,
            next,
        });
        self.states[from as usize].edges = edge_idx;
        if 2 * self.edges.len() > self.slots.len() {
            let new_len = self.slots.len() * 2;
            self.slots.clear();
            self.slots.resize(new_len, 0);
            for i in 0..self.edges.len() as u32 {
                self.place_edge(i);
            }
        } else {
            self.place_edge(edge_idx);
        }
    }
}

/// Agreement category between a lookup chain token and DFlash2's top-16 candidates at that depth.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum LookupAgreement {
    Top = 0,
    Candidate = 1,
    Absent = 2,
    Unknown = 3,
}

#[derive(Clone, Copy, Default)]
struct AccCount {
    accepted: f64,
    labels: f64,
}

/// Online Bayesian acceptance estimator for suffix-automaton proposals conditioned on match length, depth, and draft agreement.
pub struct LookupAcceptance {
    counts: [[[[AccCount; 4]; 6]; 6]; 2],
}

impl LookupAcceptance {
    const PRIOR_LABELS: f64 = 4.0;
    const HALF_LIFE: f64 = 4096.0;

    const PRIOR: [[[f32; 4]; 6]; 6] = [
        [
            [0.966, 0.214, 0.125, 0.648],
            [0.973, 0.307, 0.232, 0.709],
            [0.980, 0.516, 0.559, 0.787],
            [0.979, 0.652, 0.732, 0.830],
            [0.973, 0.569, 0.551, 0.856],
            [0.979, 0.634, 0.617, 0.911],
        ],
        [
            [0.975, 0.249, 0.153, 0.749],
            [0.980, 0.349, 0.276, 0.798],
            [0.985, 0.564, 0.614, 0.857],
            [0.984, 0.694, 0.775, 0.888],
            [0.980, 0.616, 0.607, 0.906],
            [0.984, 0.678, 0.670, 0.943],
        ],
        [
            [0.981, 0.307, 0.163, 0.812],
            [0.985, 0.419, 0.292, 0.851],
            [0.989, 0.634, 0.633, 0.897],
            [0.988, 0.753, 0.789, 0.920],
            [0.985, 0.682, 0.626, 0.933],
            [0.989, 0.738, 0.688, 0.960],
        ],
        [
            [0.987, 0.327, 0.220, 0.867],
            [0.990, 0.441, 0.374, 0.896],
            [0.992, 0.655, 0.714, 0.929],
            [0.992, 0.770, 0.844, 0.946],
            [0.990, 0.702, 0.708, 0.955],
            [0.992, 0.756, 0.761, 0.973],
        ],
        [
            [0.995, 0.648, 0.439, 0.935],
            [0.996, 0.750, 0.624, 0.950],
            [0.997, 0.878, 0.874, 0.967],
            [0.997, 0.927, 0.937, 0.975],
            [0.996, 0.899, 0.871, 0.979],
            [0.997, 0.921, 0.898, 0.988],
        ],
        [
            [0.999, 0.955, 0.859, 0.993],
            [1.000, 0.972, 0.928, 0.995],
            [1.000, 0.988, 0.982, 0.997],
            [1.000, 0.993, 0.992, 0.997],
            [1.000, 0.990, 0.981, 0.998],
            [1.000, 0.993, 0.986, 0.999],
        ],
    ];

    /// Create an estimator initialized to Splash's empirical prior table.
    pub fn new() -> Self {
        Self {
            counts: [[[[AccCount::default(); 4]; 6]; 6]; 2],
        }
    }

    #[inline]
    fn length_bucket(length: u32) -> usize {
        let bw = 32 - length.max(LookupIndex::MIN_MATCH).leading_zeros();
        (bw.saturating_sub(2) as usize).min(5)
    }

    #[inline]
    fn depth_bucket(depth: u32) -> usize {
        let bw = 32 - depth.leading_zeros();
        (bw as usize).min(5)
    }

    /// Estimate the probability that the target accepts a lookup token at `depth` from a match of `length`.
    pub fn rate(&self, sampled: bool, length: u32, depth: u32, agreement: LookupAgreement) -> f32 {
        let l = Self::length_bucket(length);
        let d = Self::depth_bucket(depth);
        let a = agreement as usize;
        let c = self.counts[usize::from(sampled)][l][d][a];
        let prior = Self::PRIOR[l][d][a] as f64;
        ((c.accepted + Self::PRIOR_LABELS * prior) / (c.labels + Self::PRIOR_LABELS)) as f32
    }

    /// Record verified lookup tokens up to the first rejection, updating decayed counts.
    pub fn observe(
        &mut self,
        sampled: bool,
        length: u32,
        verified: &[LookupAgreement],
        accepted: usize,
    ) {
        if verified.is_empty() || length < LookupIndex::MIN_MATCH {
            return;
        }
        let l = Self::length_bucket(length);
        let labels = (accepted + 1).min(verified.len());
        let decay = (-(labels as f64) / Self::HALF_LIFE).exp2();
        let table = &mut self.counts[usize::from(sampled)];
        for lb in table.iter_mut() {
            for db in lb.iter_mut() {
                for cell in db.iter_mut() {
                    cell.accepted *= decay;
                    cell.labels *= decay;
                }
            }
        }
        for (depth, &agr) in verified.iter().take(labels).enumerate() {
            let d = Self::depth_bucket(depth as u32);
            let y = if depth < accepted { 1.0 } else { 0.0 };
            let cells = &mut table[l][d];
            cells[agr as usize].accepted += y;
            cells[agr as usize].labels += 1.0;
            if agr != LookupAgreement::Unknown {
                cells[LookupAgreement::Unknown as usize].accepted += y;
                cells[LookupAgreement::Unknown as usize].labels += 1.0;
            }
        }
    }
}
