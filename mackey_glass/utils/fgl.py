"""
Future-guided learning (FGL) on the Mackey-Glass series.

The scripts in ``exp/`` print three scalar test errors and save nothing. This
module keeps the same training and evaluation logic, but returns the test
predictions as well, which the figures need. Training follows
``exp/base_exp.py`` (teacher, baseline, student); the Page-Hinkley evaluation
follows ``exp/drift_exp.py``.

Units: the series is dimensionless and time is counted in steps (one step is
one sample of ``data.pkl``). Every error is a mean squared error on bin
indices, so it is in bin index squared and is only comparable for the same
number of bins.
"""
import copy
import gzip
import hashlib
import json
import os
import pickle
import random
import tempfile
from collections import deque
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from utils.utils import KL, RNN, create_time_series_dataset, select_device

SEED = 42             # Fixed seed (dimensionless), so that the runs of a sweep are comparable
HIDDEN_SIZE = 128     # Neurons per RNN layer, as in exp/
NUM_LAYERS = 2        # Stacked RNN layers
LEARNING_RATE = 1e-4  # Adam step size (dimensionless), as in exp/
PATIENCE = 5          # Epochs without validation improvement before early stopping
MIN_DELTA = 1e-4      # Smallest validation decrease that counts as an improvement (nats)

ROOT_DIR = Path(__file__).resolve().parents[1]  # mackey_glass/, whatever the working folder
DATA_PATH = ROOT_DIR / "data.pkl"
CACHE_DIR = ROOT_DIR / "cache"  # ignored by git (.gitignore: cache*/)


# —— Data and discretisation ——

def load_data(path=DATA_PATH):
    """Loads the Mackey-Glass samples as a float64 array.

    Args:
        path (Path): pickle written by ``utils/generate.py``, holding a tensor of
            shape (T, 2). Both columns hold the same series.

    Returns:
        np.ndarray: shape (T, 2), dimensionless.
    """
    with open(path, "rb") as f:
        data = pickle.load(f)
    if hasattr(data, "detach"):  # a torch tensor
        data = data.detach().cpu().numpy()
    return np.asarray(data, dtype=np.float64)


def split_targets(series, lookback_window, forecasting_horizon, val_size, test_size):
    """Continuous targets of the train, validation and test splits.

    This repeats the slicing of ``create_time_series_dataset``, so that the bin
    edges can be recomputed here and checked against the labels that the
    loaders produce. The window ending at step t predicts the value at step
    t + forecasting_horizon - 1 (after lookback_window steps).

    Args:
        series (np.ndarray): shape (T,), dimensionless.
        lookback_window (int): input window length L (steps).
        forecasting_horizon (int): horizon H (steps). The teacher uses 1.
        val_size (float): fraction of windows in the validation split (dimensionless).
        test_size (float): fraction of windows in the test split (dimensionless).

    Returns:
        tuple: (y_train, y_val, y_test), each a 1-D array of targets in
        amplitude units (dimensionless).
    """
    y = series[lookback_window + forecasting_horizon - 1:]
    n = len(y)
    n_test = int(n * test_size)
    n_val = int(n * val_size)
    n_train = n - n_val - n_test
    return y[:n_train], y[n_train:n_train + n_val], y[-n_test:]


def bin_edges(y_train, num_bins):
    """Bin edges used by ``create_time_series_dataset``.

    The edges span the training targets, so the outer bins are open-ended
    for values outside the training range.

    Args:
        y_train (np.ndarray): training targets (dimensionless).
        num_bins (int): number of classes B (dimensionless). There are B - 1 edges.

    Returns:
        np.ndarray: shape (B - 1,), amplitude units (dimensionless).
    """
    return np.linspace(y_train.min(), y_train.max(), num_bins - 1)


def bin_centres(edges):
    """Amplitude that represents each bin label, used to draw predictions.

    Interior bins take the midpoint of their two edges. The two outer bins are
    open-ended, so they take the outermost edge.

    Args:
        edges (np.ndarray): shape (B - 1,), amplitude units (dimensionless).

    Returns:
        np.ndarray: shape (B,), amplitude units (dimensionless).
    """
    mids = 0.5 * (edges[:-1] + edges[1:])
    return np.concatenate(([edges[0]], mids, [edges[-1]]))


# —— Training ——

class EarlyStopper:
    """Stops training once the validation loss has stopped improving.

    Keeps a CPU copy of the best weights, which ``restore`` puts back. The copy
    lives on the CPU so that it survives a change of device.

    Args:
        patience (int): epochs without improvement before stopping (epochs).
        min_delta (float): smallest decrease that counts as improvement (nats).
    """

    def __init__(self, patience=PATIENCE, min_delta=MIN_DELTA):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0
        self.best_state = None

    def step(self, current_loss, model):
        """Returns True when training should stop."""
        if current_loss + self.min_delta < self.best_loss:
            self.best_loss = current_loss
            self.counter = 0
            self.best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            return False
        self.counter += 1
        return self.counter >= self.patience

    def restore(self, model):
        """Loads the best weights back into the model."""
        if self.best_state:
            model.load_state_dict(self.best_state)


def _seed_everything(seed=SEED):
    """Seeds every random generator used, so that a run is reproducible."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def _new_rnn(lookback_window, num_bins, device):
    return RNN(lookback_window, HIDDEN_SIZE, num_bins, NUM_LAYERS).to(device)


def _mean_ce(model, loader, lookback_window, device, celoss):
    """Mean cross-entropy over a loader, in nats, with the model in eval mode."""
    model.eval()
    total = 0.0
    with torch.no_grad():
        for _, x, y in loader:
            x = x.float().to(device).view(-1, 1, lookback_window)
            total += celoss(model(x), y.long().to(device)).item()
    return total / len(loader)


def _ce_step(lookback_window, device, celoss):
    """Returns a training step for a model that is trained on hard labels only."""
    def step(model, batch):
        _, x, y = batch
        x = x.float().to(device).view(-1, 1, lookback_window)
        return celoss(model(x), y.long().to(device))
    return step


def _student_step(teacher, alpha, temperature, lookback_window, device, celoss):
    """Returns the FGL training step: alpha * CE + (1 - alpha) * T^2 * KL.

    The teacher sees the window ending one step before the student's target, so
    its batch is paired with the student's batch by the caller (zip). The
    teacher is frozen: its logits come from a no-grad forward pass.
    """
    def step(student, batch):
        (_, x_s, y_s), (_, x_t, _) = batch
        x_s = x_s.float().to(device).view(-1, 1, lookback_window)
        y_s = y_s.long().to(device)
        x_t = x_t.float().to(device).view(-1, 1, lookback_window)
        with torch.no_grad():
            logits_t = teacher(x_t)
        outputs = student(x_s)
        return alpha * celoss(outputs, y_s) + KL(outputs, logits_t, temperature, alpha)
    return step


def _fit(model, epoch_batches, step_loss, val_loss, epochs, patience):
    """Trains with Adam and early stopping on the validation cross-entropy.

    Args:
        model (nn.Module): model to train, in place.
        epoch_batches (callable): returns an iterable of batches for one epoch.
        step_loss (callable): (model, batch) -> loss tensor to minimise.
        val_loss (callable): model -> validation cross-entropy (nats).
        epochs (int): maximum number of epochs (epochs).
        patience (int): epochs without improvement before stopping (epochs).

    Returns:
        dict: best_val_ce (nats) and epochs_run (epochs).
    """
    opt = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    stopper = EarlyStopper(patience=patience)
    epochs_run = 0
    for epoch in range(epochs):
        model.train()
        for batch in epoch_batches():
            loss = step_loss(model, batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        epochs_run = epoch + 1
        if stopper.step(val_loss(model), model):
            break
    stopper.restore(model)
    model.eval()
    return {"best_val_ce": stopper.best_loss, "epochs_run": epochs_run}


# —— Evaluation ——

def predict_argmax(model, loader, lookback_window, device):
    """Most probable bin of each sample, with the true labels.

    Args:
        model (nn.Module): trained model.
        loader (DataLoader): batches of (index, window, label).
        lookback_window (int): input window length L (steps).
        device (torch.device): device on which the model runs.

    Returns:
        tuple: (pred, labels), two int64 arrays of shape (n,), bin indices.
    """
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for _, x, y in loader:
            x = x.float().to(device).view(-1, 1, lookback_window)
            preds.append(model(x).argmax(dim=1).cpu().numpy())
            labels.append(y.long().numpy())
    return np.concatenate(preds), np.concatenate(labels)


def _page_hinkley_update(error, state, delta):
    """One step of the Page-Hinkley test on the running mean of the error."""
    state["t"] += 1
    m_prev = state["m"]
    state["m"] += (error - state["m"]) / state["t"]
    state["PH"] = max(0.0, state["PH"] + (error - m_prev - delta))
    return state


def predict_page_hinkley(model, loader, lookback_window, device, ph):
    """Predicts sample by sample, and retrains on recent data when drift is detected.

    This is the test-time adaptation of ``exp/drift_exp.py``. The model is
    copied first, so the caller's model is not changed.

    Args:
        model (nn.Module): trained model (copied, not modified).
        loader (DataLoader): batches of (index, window, label).
        lookback_window (int): input window length L (steps).
        device (torch.device): device on which the model runs.
        ph (dict): keys delta (bin index squared, allowance of the test),
            lambda_thr (bin index squared, detection threshold),
            window_size (batches kept for retraining) and
            retrain_epochs (epochs of retraining on that window).

    Returns:
        tuple: (pred, labels), two int64 arrays of shape (n,), bin indices.
    """
    model = copy.deepcopy(model)
    model.eval()
    celoss = nn.CrossEntropyLoss()
    mse = nn.MSELoss()
    opt = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    state = {"m": 0.0, "PH": 0.0, "t": 0}
    window = deque(maxlen=ph["window_size"])
    preds, labels = [], []

    for _, x, y in loader:
        x = x.float().to(device).view(-1, 1, lookback_window)
        y_int = y.long().to(device)
        with torch.no_grad():
            pred = model(x).argmax(dim=1)
        preds.append(pred.cpu().numpy())
        labels.append(y.long().numpy())

        # The error is measured before any adaptation on this batch
        err = mse(pred.float(), y_int.float()).item()
        state = _page_hinkley_update(err, state, ph["delta"])
        window.append((x.cpu(), y_int.cpu()))

        if state["PH"] > ph["lambda_thr"] and len(window) == ph["window_size"]:
            model.train()
            for _ in range(ph["retrain_epochs"]):
                for wx, wy in window:
                    loss = celoss(model(wx.to(device)), wy.to(device))
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            model.eval()
            state = {"m": 0.0, "PH": 0.0, "t": 0}
            window.clear()

    return np.concatenate(preds), np.concatenate(labels)


def _check_labels(truth, edges, labels, name):
    """Raises if the loader's bin labels differ from the bins recomputed here."""
    if not np.array_equal(np.digitize(truth, edges), labels):
        raise RuntimeError(f"{name}: loader labels do not match the recomputed bins")


# —— One horizon ——

def run_horizon(horizon, num_bins, alphas, *, lookback_window=1, batch_size=1,
                epochs=20, temperature=4.0, val_size=0.2, test_size=0.2,
                patience=PATIENCE, use_ph=False, ph=None, debug=1,
                device="cpu", single_thread=False):
    """Trains the teacher, the baseline and one FGL student per alpha, then tests them.

    Every model is seeded just before its creation, so each student starts from
    the same weights whatever its alpha. The teacher is trained once and shared.

    Args:
        horizon (int): forecasting horizon H (steps). The student predicts the value at t + H.
        num_bins (int): number of bins B (dimensionless).
        alphas (list of float): weights alpha in [0, 1] of the cross-entropy term.
        lookback_window (int): input window length L (steps).
        batch_size (int): samples per gradient step (dimensionless).
        epochs (int): maximum number of epochs per model (epochs).
        temperature (float): distillation temperature T (dimensionless).
        val_size (float): fraction of windows in validation (dimensionless).
        test_size (float): fraction of windows in test (dimensionless).
        patience (int): early-stopping patience (epochs).
        use_ph (bool): if True, test-time Page-Hinkley adaptation is used.
        ph (dict or None): Page-Hinkley settings, see predict_page_hinkley. Required if use_ph.
        debug (int): reduction factor for quick tests; the epochs are divided by it.
            Use 1 in production.
        device (str): 'cpu' (default), 'mps', 'cuda' or 'auto'. The CPU is faster
            for these small RNNs with small batches (see utils.select_device).
        single_thread (bool): limit torch to one thread, for worker processes.

    Returns:
        dict: horizon, num_bins, alphas, lookback_window, batch_size, epochs
        (effective), use_ph, ph; edges (dict with 'teacher' and 'student', bin
        edges in amplitude units); edge_gap (largest difference between the two
        sets of edges, amplitude units); y_train (student training targets,
        dimensionless); teacher, baseline (each a dict with pred, label, truth,
        mse), student (dict keyed by alpha, same content); stopping (early-stopping
        information of each model).
    """
    if single_thread:
        torch.set_num_threads(1)
    if use_ph and ph is None:
        raise ValueError("use_ph=True needs the Page-Hinkley settings in ph")

    dev = select_device(device)
    epochs = max(1, epochs // debug)
    data = load_data()
    series = data[:, 0]
    celoss = nn.CrossEntropyLoss()
    shared = dict(lookback_window=lookback_window, num_bins=num_bins,
                  val_size=val_size, test_size=test_size, batch_size=batch_size)

    # Teacher: 1-step target, its window offset by H - 1 so it sees x[t + H - 1]
    t_train, t_val, t_test, _, _ = create_time_series_dataset(
        data=data, forecasting_horizon=1, offset=horizon - 1, **shared)
    # Student: H-step target, no offset
    s_train, s_val, s_test, _, _ = create_time_series_dataset(
        data=data, forecasting_horizon=horizon, offset=0, **shared)

    yT_train, _, yT_test = split_targets(series, lookback_window, 1, val_size, test_size)
    yS_train, _, yS_test = split_targets(series, lookback_window, horizon, val_size, test_size)
    edges_T = bin_edges(yT_train, num_bins)
    edges_S = bin_edges(yS_train, num_bins)

    def evaluate(model, loader):
        if use_ph:
            return predict_page_hinkley(model, loader, lookback_window, dev, ph)
        return predict_argmax(model, loader, lookback_window, dev)

    # —— Teacher ——
    _seed_everything()
    teacher = _new_rnn(lookback_window, num_bins, dev)
    teacher_info = _fit(teacher, lambda: t_train,
                        _ce_step(lookback_window, dev, celoss),
                        lambda m: _mean_ce(m, t_val, lookback_window, dev, celoss),
                        epochs, patience)
    teacher.eval()  # explicit: the student step needs the teacher frozen

    # —— Baseline: hard labels at horizon H, no teacher ——
    _seed_everything()
    baseline = _new_rnn(lookback_window, num_bins, dev)
    baseline_info = _fit(baseline, lambda: s_train,
                         _ce_step(lookback_window, dev, celoss),
                         lambda m: _mean_ce(m, s_val, lookback_window, dev, celoss),
                         epochs, patience)

    # —— Students: alpha * CE + (1 - alpha) * T^2 * KL to the teacher ——
    students, student_info = {}, {}
    for alpha in alphas:
        _seed_everything()
        student = _new_rnn(lookback_window, num_bins, dev)
        student_info[alpha] = _fit(
            student, lambda: zip(s_train, t_train),
            _student_step(teacher, alpha, temperature, lookback_window, dev, celoss),
            lambda m: _mean_ce(m, s_val, lookback_window, dev, celoss),
            epochs, patience)
        students[alpha] = student

    # —— Test: predictions, true labels and the matching continuous truth ——
    def pack(model, loader, truth_full, offset, edges, name):
        pred, labels = evaluate(model, loader)
        truth = truth_full[offset:offset + len(labels)]
        _check_labels(truth, edges, labels, name)
        return {"pred": pred, "label": labels, "truth": truth,
                "mse": float(np.mean((pred - labels) ** 2))}

    out = {
        "horizon": horizon,
        "num_bins": num_bins,
        "alphas": list(alphas),
        "lookback_window": lookback_window,
        "batch_size": batch_size,
        "epochs": epochs,
        "use_ph": use_ph,
        "ph": ph,
        "edges": {"teacher": edges_T, "student": edges_S},
        "edge_gap": float(np.max(np.abs(edges_T - edges_S))),
        "y_train": yS_train,
        "teacher": pack(teacher, t_test, yT_test, horizon - 1, edges_T, "teacher"),
        "baseline": pack(baseline, s_test, yS_test, 0, edges_S, "baseline"),
        "student": {a: pack(m, s_test, yS_test, 0, edges_S, f"student alpha={a}")
                    for a, m in students.items()},
        "stopping": {"teacher": teacher_info, "baseline": baseline_info,
                     "student": student_info},
    }
    return out


# —— Caching ——

def _data_fingerprint(path=DATA_PATH):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def _params_key(params):
    """Short hash of every parameter that changes a result, and of the data file."""
    payload = json.dumps({**params, "data_sha256": _data_fingerprint()},
                         sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def _atomic_write_gzip_pickle(obj, path):
    """Writes to a temporary file, then renames it, so no half-written cache is read."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(fd)
    try:
        with gzip.open(tmp, "wb") as f:
            pickle.dump(obj, f)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def cached(name, params, compute, recompute=False, cache_dir=CACHE_DIR):
    """Returns compute() from a cache file, computing and storing it if missing.

    Files are named ``{date ISO}_{name}_{hash}.pkl.gz``. The hash covers
    ``params`` and the content of data.pkl. The date is the day of computation,
    so the newest file with the right hash is used.

    Args:
        name (str): short label of the result, without underscores.
        params (dict): JSON-serialisable parameters that determine the result.
        compute (callable): function without arguments that returns the result.
        recompute (bool): if True, ignore the cache and compute again.
        cache_dir (Path): folder of the cache files.

    Returns:
        The cached or freshly computed result.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = _params_key(params)
    if not recompute:
        hits = sorted(cache_dir.glob(f"*_{name}_{key}.pkl.gz"))
        if hits:
            with gzip.open(hits[-1], "rb") as f:
                return pickle.load(f)
    result = compute()
    _atomic_write_gzip_pickle(result, cache_dir / f"{date.today().isoformat()}_{name}_{key}.pkl.gz")
    return result


def run_cached(name, recompute=False, **params):
    """Runs run_horizon for one horizon through the cache."""
    return cached(name, params, lambda: run_horizon(**params), recompute=recompute)


def _run_job(params, recompute, single_thread):
    return cached("horizon", params,
                  lambda: run_horizon(**params, single_thread=single_thread),
                  recompute=recompute)


def sweep_horizons(horizons, num_bins_list, alphas, *, debug=1, recompute=False,
                   n_jobs=None, use_ph=False, ph=None, **run_kwargs):
    """Runs run_horizon for every horizon and number of bins, in parallel.

    Each job runs on the CPU with one torch thread, in its own process (loky).
    This keeps the workers away from the MPS context of the parent process.

    Args:
        horizons (iterable of int): forecasting horizons H (steps). With debug > 1,
            only every debug-th horizon is kept.
        num_bins_list (iterable of int): numbers of bins B (dimensionless).
        alphas (iterable of float): alpha values of the students.
        debug (int): reduction factor for quick tests (1 in production).
        recompute (bool): if True, ignore the cache.
        n_jobs (int or None): worker processes. None uses os.cpu_count().
        use_ph (bool): test-time Page-Hinkley adaptation on or off.
        ph (dict or None): Page-Hinkley settings.
        **run_kwargs: other arguments of run_horizon (lookback_window, batch_size, ...).

    Returns:
        list of dict: one run_horizon result per (number of bins, horizon) pair.
    """
    horizons = list(horizons)[::debug]
    n_jobs = os.cpu_count() if n_jobs is None else n_jobs
    jobs = [dict(horizon=h, num_bins=b, alphas=list(alphas), use_ph=use_ph, ph=ph,
                 debug=debug, **run_kwargs)
            for b in num_bins_list for h in horizons]
    if n_jobs == 1:
        return [_run_job(j, recompute, single_thread=False) for j in jobs]
    return joblib.Parallel(n_jobs=n_jobs)(
        joblib.delayed(_run_job)(j, recompute, True) for j in jobs)


def mse_table(results):
    """Long-format table of the test MSE of the baseline and of each student.

    Args:
        results (list of dict): output of sweep_horizons or run_horizon.

    Returns:
        pd.DataFrame: columns horizon (steps), num_bins (dimensionless),
        model (label) and mse (bin index squared).
    """
    rows = []
    for r in results:
        base = dict(horizon=r["horizon"], num_bins=r["num_bins"])
        rows.append({**base, "model": "Baseline", "mse": r["baseline"]["mse"]})
        for alpha, res in r["student"].items():
            rows.append({**base, "model": f"FGL α = {alpha:.1f}", "mse": res["mse"]})
    return pd.DataFrame(rows)


REFERENCE_BINS = 25  # Bin count in which the comparisons of the notebook are expressed


def to_reference_bins(mse, num_bins, reference_bins=REFERENCE_BINS):
    """Expresses an MSE on bin indices in the units of another bin count.

    With B bins over the same amplitude range, a bin has width R / (B - 1). An
    amplitude error therefore becomes an index error proportional to B - 1, and
    the MSE on indices scales with (B - 1)^2. Multiplying by
    ((reference_bins - 1) / (num_bins - 1))^2 gives the value that the same
    amplitude error would have on the reference grid. For 50 bins against 25 this
    factor is (24 / 49)^2, about 0.24.

    This is an approximation: it assumes the error is spread evenly within each bin.

    Args:
        mse (float or np.ndarray): MSE in bin index squared (dimensionless).
        num_bins (int): bin count in which mse was measured (dimensionless).
        reference_bins (int): bin count of the reference grid (dimensionless).

    Returns:
        float or np.ndarray: the MSE in reference-bin index squared (dimensionless).
    """
    return mse * ((reference_bins - 1) / (num_bins - 1)) ** 2
