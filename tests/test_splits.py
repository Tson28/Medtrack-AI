import itertools

import pytest

from medtrack.config import SplitConfig
from medtrack.data.annotations import read_sessions_json
from medtrack.data.splits import (
    FoldAssignment,
    LeakageError,
    SplitAssignment,
    build_splits,
    clip_to_split,
    kfold_subjects,
    make_splits,
    read_splits,
    select_hard_subjects,
)

NAMES = ("train", "val", "test", "hard_test")


def test_no_subject_shared_between_sets(synthetic_root, cfg):
    """Nghiệm thu: không có subject trùng giữa các tập."""
    split = read_splits(synthetic_root / cfg.data.splits_file)
    sets = {n: set(getattr(split, n)) for n in NAMES}
    for a, b in itertools.combinations(NAMES, 2):
        assert sets[a].isdisjoint(sets[b]), f"{a} và {b} có subject trùng: {sets[a] & sets[b]}"
    sessions = read_sessions_json(synthetic_root / cfg.data.sessions_file)
    assert set().union(*sets.values()) == {s.subject_id for s in sessions}
    assert all(len(sets[n]) >= 1 for n in NAMES)
    split.assert_disjoint()


def test_all_clips_of_a_subject_stay_in_one_set(synthetic_root, cfg):
    split = read_splits(synthetic_root / cfg.data.splits_file)
    sessions = read_sessions_json(synthetic_root / cfg.data.sessions_file)
    mapping = clip_to_split(split, sessions)
    assert len(mapping) == len(sessions)
    per_subject: dict[str, set[str]] = {}
    for s in sessions:
        per_subject.setdefault(s.subject_id, set()).add(mapping[s.session_id])
    assert all(len(v) == 1 for v in per_subject.values())


def test_hard_test_is_held_out_and_hardest(synthetic_root, cfg):
    split = read_splits(synthetic_root / cfg.data.splits_file)
    sessions = read_sessions_json(synthetic_root / cfg.data.sessions_file)
    hard = cfg.data.hard_conditions

    def score(subj):
        rows = [s for s in sessions if s.subject_id == subj]
        return sum(
            s.lighting in hard.lighting or s.camera_angle in hard.camera_angle for s in rows
        ) / len(rows)

    assert len(split.hard_test) == cfg.data.split.hard_test_subjects
    others = set(split.train) | set(split.val) | set(split.test)
    assert min(score(h) for h in split.hard_test) >= max(score(o) for o in others)
    assert select_hard_subjects(sessions, hard, 1, seed=0) == split.hard_test


def test_kfold_only_uses_train_and_val_subjects(synthetic_root, cfg):
    split = read_splits(synthetic_root / cfg.data.splits_file)
    pool = set(split.train) | set(split.val)
    assert len(split.folds) == cfg.data.split.kfold
    seen_val: list[str] = []
    for fd in split.folds:
        assert set(fd.train).isdisjoint(fd.val)
        assert set(fd.train) | set(fd.val) == pool
        seen_val += fd.val
    assert sorted(seen_val) == sorted(pool)  # mỗi subject ở val của đúng một fold
    assert not (set(split.test) | set(split.hard_test)) & pool


@pytest.mark.parametrize("n", [3, 4, 5, 7, 10, 13, 30])
@pytest.mark.parametrize("seed", range(10))
def test_disjoint_and_complete_for_many_sizes_and_seeds(n, seed):
    ids = [f"s{i}" for i in range(n)]
    sp = make_splits(ids, SplitConfig(), seed)
    all_ = [s for name in NAMES for s in getattr(sp, name)]
    assert sorted(all_) == sorted(ids) and len(all_) == len(set(all_))
    assert min(len(sp.train), len(sp.val), len(sp.test)) >= 1
    sp.assert_disjoint()


def test_reproducible_and_seed_dependent():
    ids = [f"s{i}" for i in range(20)]
    a = make_splits(ids, SplitConfig(), 1)
    assert a == make_splits(ids[::-1], SplitConfig(), 1)  # không phụ thuộc thứ tự đầu vào
    assert any(a != make_splits(ids, SplitConfig(), s) for s in range(2, 8))


def test_too_few_subjects_raises():
    with pytest.raises(ValueError):
        make_splits(["a", "b"], SplitConfig(), 0)
    with pytest.raises(ValueError):
        kfold_subjects(["a", "b", "c"], 5, 0)


def test_unknown_hard_subject_raises():
    with pytest.raises(ValueError):
        make_splits(["a", "b", "c"], SplitConfig(), 0, hard_subjects=["zzz"])


def test_leakage_is_detected():
    with pytest.raises(LeakageError):
        SplitAssignment(seed=0, train=["a", "b"], val=["c"], test=["a"]).assert_disjoint()
    with pytest.raises(LeakageError):
        SplitAssignment(
            seed=0, train=["a"], val=["b"], test=["c"], hard_test=["c"]
        ).assert_disjoint()
    leaky_fold = FoldAssignment(fold=0, train=["a", "b"], val=["b"])
    with pytest.raises(LeakageError):
        SplitAssignment(
            seed=0, train=["a", "b"], val=["x"], test=["c"], folds=[leaky_fold]
        ).assert_disjoint()
    uses_test = FoldAssignment(fold=0, train=["a"], val=["c"])
    with pytest.raises(LeakageError):
        SplitAssignment(
            seed=0, train=["a"], val=["b"], test=["c"], folds=[uses_test]
        ).assert_disjoint()


def test_build_splits_on_synthetic_sessions(synthetic_root, cfg):
    sessions = read_sessions_json(synthetic_root / cfg.data.sessions_file)
    sp = build_splits(cfg.data, sessions, 0)
    assert (len(sp.train), len(sp.val), len(sp.test), len(sp.hard_test)) == (5, 2, 2, 1)
