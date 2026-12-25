import numpy as np
import pytest

from ecgauth.experiments.data import build_ecg_corpus, build_eeg_corpus
from ecgauth.experiments.pipeline import evaluate_single, run_ecg
from ecgauth.experiments.protocol import ProtocolBuilder, make_splits


def test_splits_are_disjoint_and_cover_everyone():
    rpp = {f"P{i:02d}": (1 if i % 17 == 0 else 3) for i in range(90)}
    for sp in make_splits(rpp, 5, 0):
        groups = [sp.dev_fit, sp.dev_cal, sp.dev_unknown, sp.enrolled, sp.unknown]
        flat = [p for g in groups for p in g]
        assert len(flat) == len(set(flat)) == 90
        assert all(rpp[p] >= 2 for p in sp.enrolled + sp.dev_cal)         # enrolled users need a probe recording
    a, b = make_splits(rpp, 2, 0), make_splits(rpp, 2, 0)
    assert a[1].to_dict() == b[1].to_dict()                                  # reproducible
    assert a[0].to_dict() != a[1].to_dict()


@pytest.fixture(scope="module")
def corpus(bundled_ecg_root, tmp_path_factory):
    return build_ecg_corpus(bundled_ecg_root, ("waveform",), tmp_path_factory.mktemp("cache"))


def test_enrollment_uses_earliest_record_and_never_appears_as_probe(corpus):
    b = ProtocolBuilder(corpus, 5)
    v = b.views(["Person_01", "Person_02"], True)
    assert {a.record for a in v.enrollment["Person_01"]} == {"Person_01/rec_1"}
    assert all(a.record != "Person_01/rec_1" for a in v.probes)
    assert {a.condition for a in v.probes} <= {"same_day", "cross_day"}


def test_unknown_persons_never_enroll(corpus):
    b = ProtocolBuilder(corpus, 5)
    v = b.views(["Person_03"], False)
    assert not v.enrollment and {a.condition for a in v.probes} == {"unknown"}


def test_end_to_end_ecg_protocol_on_bundled_persons(corpus):
    from ecgauth.experiments.protocol import Split

    b = ProtocolBuilder(corpus, 5)
    sp = Split(0, ["Person_01", "Person_02"], ["Person_03", "Person_04"], [], ["Person_05", "Person_03"], ["Person_01"])
    res = evaluate_single(run_ecg(b, sp, "correlation", "waveform"))
    assert res["enrolled_impostor"]["n_genuine"] > 0 and res["unknown_impostor"]["n_impostor"] > 0
    assert 0.0 <= res["enrolled_impostor"]["eer"] <= 0.5


def test_chimeric_pairing_is_a_permutation(corpus):
    eeg = build_eeg_corpus("C", 0, n_subjects=5, n_sessions=3)
    b = ProtocolBuilder(corpus, 5, eeg, pairing_seed=3)
    assert sorted(b.pairing.values()) == list(range(5))
    v = b.views(["Person_01"], True)
    assert {a.eeg_session for a in v.enrollment["Person_01"]} == {0}
    assert {a.eeg_session for a in v.probes} <= {1, 2}
    with pytest.raises(ValueError):
        ProtocolBuilder(corpus, 5, build_eeg_corpus("C", 0, n_subjects=3, n_sessions=2))
    assert np.all([0 <= a.eeg_epoch for a in v.probes])
