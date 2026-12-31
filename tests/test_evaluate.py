import numpy as np
import pytest

from qugs import evaluate


def test_metrics_real_and_balanced():
    # 2 damaged frames (1 found), 8 undamaged (2 false alarms)
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    pred = np.array([1, 0, 1, 1, 0, 0, 0, 0, 0, 0])
    real = evaluate.binary_metrics(y, pred, pred.astype(float))
    assert (real["tp"], real["fn"], real["fp"], real["tn"]) == (1, 1, 2, 6)
    assert real["accuracy"] == pytest.approx(0.7)
    assert real["precision"] == pytest.approx(1 / 3)
    assert real["recall"] == 0.5 and real["fpr"] == 0.25 and real["fnr"] == 0.5
    balanced = evaluate.binary_metrics(y, pred, pred.astype(float), balanced=True)
    assert balanced["recall"] == 0.5 and balanced["fpr"] == pytest.approx(0.25)
    assert balanced["precision"] == pytest.approx(0.5 / 0.75)
    assert balanced["accuracy"] == pytest.approx(0.625)


def test_pod_localization_and_false_alarms():
    # three joint models, recordings U, D1, D2, D3, four frames each
    def predictions(rows):
        return np.array([[1] * k + [0] * (4 - k) for k in rows])

    pod = evaluate.pod_map([predictions([0, 4, 0, 2]), predictions([3, 1, 4, 2]), predictions([0, 0, 0, 1])])
    assert pod.shape == (4, 3)
    assert pod[1].tolist() == [1.0, 0.25, 0.0]
    result = evaluate.localization(pod)
    assert result["correct"] == {1: True, 2: True, 3: False}
    assert result["accuracy"] == pytest.approx(2 / 3)
    alarms = evaluate.false_alarms(pod)
    assert alarms["count"] == 1 and alarms["on undamaged structure"] == 1
    assert alarms["rate"] == pytest.approx(1 / 9)


def test_tied_pod_is_not_a_localization():
    assert evaluate.localization(np.zeros((31, 30)))["accuracy"] == 0.0


def test_partial_joint_list():
    pod = np.zeros((31, 2))
    pod[5, 0] = pod[9, 1] = 0.9
    assert evaluate.localization(pod, joints=[5, 9])["accuracy"] == 1.0
    assert evaluate.false_alarms(pod, joints=[5, 9])["count"] == 0


def test_central_pod():
    pred = np.zeros((31, 4), dtype=int)
    pred[2] = [2, 2, 2, 0]
    pod = evaluate.central_pod(pred)
    assert pod.shape == (31, 30) and pod[2, 1] == 0.75 and pod[0].sum() == 0


def test_mean_sd():
    assert evaluate.mean_sd([1.0, 2.0, 3.0]) == "2.0000 ± 1.0000"
