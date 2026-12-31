import numpy as np
import pytest
import torch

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


class FixedOutputs(torch.nn.Module):
    """Reads its class outputs straight from the first samples of sensor 1."""

    def __init__(self):
        super().__init__()
        self.unused = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return x[:, 0, :31]


def test_central_metrics_match_a_hand_count():
    # 31 recordings, 4 frames each. All frames right, except that D2's last frame is called undamaged
    # and one undamaged frame is called joint 5.
    chosen = np.repeat(np.arange(31)[:, None], 4, axis=1)
    chosen[2, 3], chosen[0, 0] = 0, 5
    x = np.zeros((31, 4, 30, 40), np.float32)
    for s, f in np.ndindex(31, 4):
        x[s, f, 0, chosen[s, f]] = 1.0
    result = evaluate.evaluate_central(FixedOutputs(), x)
    assert np.array_equal(result["pred"], chosen)
    assert result["accuracy"] == pytest.approx(122 / 124)
    assert result["confusion"][2, 0] == 1 and result["confusion"][0, 5] == 1
    two, five = result["joints"][2]["real"], result["joints"][5]["real"]
    assert (two["tp"], two["fn"], two["fp"]) == (3, 1, 0)
    assert (five["tp"], five["fn"], five["fp"]) == (4, 0, 1)
    assert result["joints"][9]["real"]["roc_auc"] == 1.0

    table = evaluate.metric_table(result["joints"])
    assert list(table.index) == list(range(1, 31))
    assert table.loc[2, "real_recall"] == 0.75 and "real_tp" not in table
    summary = evaluate.metric_summary(table)
    assert summary.loc["recall", "real mix, mean"] == pytest.approx((29 + 0.75) / 30)

    pod = evaluate.central_pod(result["pred"])
    column = evaluate.summarize(table, pod, watch=(5,))
    assert column["localized recordings (of 30)"] == 30 and column["false alarms (of 900)"] == 0
    assert column["PoD of joint 5 on the undamaged frame"] == 0.25
    saved = evaluate.pod_table(pod)
    assert saved.loc["U", 5] == 0.25 and saved.loc["D2", 2] == 0.75
