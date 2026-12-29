use super::*;
use crate::pinyin_trie::tests::test_index;

#[derive(Clone, Debug)]
struct MockKv {
    tokens: Vec<u32>,
    epoch: usize,
}

impl BeamKv for MockKv {
    fn estimated_suffix_bytes(&self) -> usize {
        self.tokens.len() * size_of::<u32>()
    }
}

#[derive(Default)]
struct MockModel<'a> {
    resets: std::cell::Cell<usize>,
    steps: std::cell::Cell<usize>,
    cancel_on_step: Option<&'a AtomicU64>,
}

impl MockModel<'_> {
    fn scores(path: &[u32], ids: impl IntoIterator<Item = u32>) -> Vec<f32> {
        ids.into_iter()
            .map(|id| match (path.first(), path.last(), id) {
                (_, Some(6), 7) | (_, Some(7), 1) => -0.25,
                (Some(9), _, 0) => -1.0,
                (_, _, 0..=3 | 6 | 7) => -0.5,
                _ => -6.0,
            })
            .collect()
    }
}

impl BeamLmBackend for &MockModel<'_> {
    type Kv = MockKv;

    fn reset_beam_pool(self) {
        self.resets.set(self.resets.get() + 1);
    }

    fn free_beam_slots(self) -> usize {
        usize::MAX
    }

    fn ensure_prefix_cached(self, prefix_ids: &[u32], _: &[f32]) -> Option<(Self::Kv, Vec<f32>)> {
        Some((
            MockKv {
                tokens: prefix_ids.to_vec(),
                epoch: self.resets.get(),
            },
            MockModel::scores(prefix_ids, 0..10),
        ))
    }

    fn step_beams_gather_lps(
        self,
        parents: &[&Self::Kv],
        next_tokens: &[u32],
        allowed_ids: &[u32],
        _: &[f32],
    ) -> Option<(Vec<f32>, Vec<Self::Kv>)> {
        assert_eq!(parents.len(), next_tokens.len());
        self.steps.set(self.steps.get() + parents.len());
        let mut scores = Vec::new();
        let mut children = Vec::new();
        for (parent, token) in parents.iter().zip(next_tokens) {
            assert_eq!(
                parent.epoch,
                self.resets.get(),
                "stale branch after pool reset"
            );
            let mut child = (*parent).clone();
            child.tokens.push(*token);
            scores.extend(MockModel::scores(
                &child.tokens,
                allowed_ids.iter().copied(),
            ));
            children.push(child);
        }
        if let Some(seq) = self.cancel_on_step {
            seq.fetch_add(1, Ordering::Release);
        }
        Some((scores, children))
    }
}

fn decode_mock(
    model: &MockModel<'_>,
    idx: &TokenPinyinIndex,
    input: &str,
    context: &str,
    cache: Option<&mut BeamSearchCache<MockKv>>,
    cancel: Option<BeamCancelToken<'_>>,
) -> Vec<NeuralBeamCandidate> {
    decode_constrained_beam_with_backend(
        model,
        idx,
        context,
        "",
        if context.is_empty() { &[8] } else { &[9] },
        &[],
        &[],
        0.0,
        input,
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        true,
        ScoringMode::OpenContextual,
        8,
        false,
        cache,
        &[],
        cancel,
        BeamSearchConfig::default(),
        ChannelConfig::default(),
    )
}

#[test]
fn route_a_scores_multi_token_mixed_input_with_context() {
    let model = MockModel::default();
    let idx = test_index();
    let out = decode_mock(&model, &idx, "zaivscodeli", "", None, None);
    assert_eq!(out[0].text, "在 VSCode 里");
    assert_eq!(out[0].consumed_bytes, 11);
    assert!((out[0].lm_log_prob - (-1.5)).abs() < 1e-6);
    assert!(model.steps.get() > 1);
    let contextual = decode_mock(&model, &idx, "zaivscodeli", "前文", None, None);
    assert_eq!(contextual[0].text, out[0].text);
    assert!((contextual[0].lm_log_prob - (-2.0)).abs() < 1e-6);
}

fn assert_matches_fresh(
    idx: &TokenPinyinIndex,
    input: &str,
    context: &str,
    actual: &[NeuralBeamCandidate],
) -> usize {
    // A fresh decode resets its pool. Keep the incremental model's handles valid.
    let reference = MockModel::default();
    let fresh = decode_mock(&reference, idx, input, context, None, None);
    assert!(!fresh.is_empty());
    assert_eq!(actual.len(), fresh.len());
    for (cached, fresh) in actual.iter().zip(&fresh) {
        assert_eq!(cached.text, fresh.text);
        assert_eq!(cached.score.to_bits(), fresh.score.to_bits());
    }
    reference.steps.get()
}

#[test]
fn route_a_reuses_the_prefix_on_append_and_backspace() {
    let model = MockModel::default();
    let idx = test_index();
    let mut cache = BeamSearchCache::default();
    let initial = "zailiyongbazaili";
    let append = "zailiyongbazailiba";
    assert!(!decode_mock(&model, &idx, initial, "", Some(&mut cache), None).is_empty());
    for input in [append, initial] {
        model.steps.set(0);
        let actual = decode_mock(&model, &idx, input, "", Some(&mut cache), None);
        let fresh_steps = assert_matches_fresh(&idx, input, "", &actual);
        assert!(model.steps.get() < fresh_steps);
        assert_eq!(model.resets.get(), 1);
    }
}

#[test]
fn route_a_resets_after_context_change_and_explicit_clear() {
    let model = MockModel::default();
    let idx = test_index();
    let mut cache = BeamSearchCache::default();
    let input = "zailiyongbazaili";
    for (context, resets) in [("", 1), ("前文", 2)] {
        let actual = decode_mock(&model, &idx, input, context, Some(&mut cache), None);
        assert_matches_fresh(&idx, input, context, &actual);
        assert_eq!(model.resets.get(), resets);
    }
    cache.clear();
    let actual = decode_mock(&model, &idx, input, "前文", Some(&mut cache), None);
    assert_matches_fresh(&idx, input, "前文", &actual);
    assert_eq!(model.resets.get(), 3);
}

#[test]
fn route_a_resumes_after_cancellation() {
    let seq = AtomicU64::new(0);
    let mut model = MockModel {
        cancel_on_step: Some(&seq),
        ..Default::default()
    };
    let idx = test_index();
    let mut cache = BeamSearchCache::default();
    let cancel = BeamCancelToken::new(&seq, 0);
    let out = decode_mock(
        &model,
        &idx,
        "zailiyongba",
        "",
        Some(&mut cache),
        Some(cancel),
    );
    assert!(out.is_empty());
    assert_eq!(seq.load(Ordering::Acquire), 1);
    assert!(model.steps.get() > 0);

    model.cancel_on_step = None;
    let next = BeamCancelToken::new(&seq, 1);
    let input = "zailiyongbazai";
    let out = decode_mock(&model, &idx, input, "", Some(&mut cache), Some(next));
    assert_matches_fresh(&idx, input, "", &out);
}
