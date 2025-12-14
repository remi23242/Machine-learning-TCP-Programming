#!/usr/bin/env python3
"""
Safe TCP server with extended Seaborn plotting + full statistics suite + ML extension.
Protocol (client -> server):
    4-byte big-endian length + UTF-8 command string

Commands supported (keeps all your original commands):
    load:<path>
    plot:<type>:<x>:<y>
    plot:<type>:<column>
    stat:<stat-type>:<column>
    stat:<stat-type>:<col1>:<col2>
    exit

New ML commands (Iteration 3 additions):
    ml:train_linear_regression:<target>:<feat1,feat2,...>[:seed=<int>]
        -> trains LinearRegression, stores model, returns model name + metrics
        -> ALSO sends a regression plot image (actual vs predicted + regression line)
    ml:predict:<model_name>:<val1,val2,...>
        -> returns prediction for given model
        -> ALSO sends an annotated plot with the predicted point (if model has test data)
    ml:score:<model_name>:<metric>
        -> returns metric (mse/mae/r2) computed on the model's held-out test set
        -> ALSO sends residuals histogram image
    ml:kmeans:<n_clusters>:<col1,col2,...>
        -> runs KMeans clustering, returns summary and (if 2 cols) an image

Server -> Client responses:
    Text:  b'T' + 4-byte length + UTF-8 text payload
    Image: b'I' + 4-byte length + raw JPEG bytes
"""

import io
import os
import socket
import struct
import threading
import time
import traceback

# force headless matplotlib backend to avoid GUI warnings in threads
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# ML imports (ensure these are installed in your venv)
try:
    import joblib
    import numpy as np
    from sklearn.cluster import KMeans
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import train_test_split
except Exception:
    # We'll raise during ML command if modules aren't present
    np = None
    LinearRegression = None
    KMeans = None
    train_test_split = None
    mean_squared_error = None
    mean_absolute_error = None
    r2_score = None
    joblib = None

HOST = "0.0.0.0"
PORT = 12345

DATA_DF = None
DATA_LOCK = threading.Lock()

# ML model storage (in-memory meta + disk)
ML_MODELS = {}  # model_name -> { model, features, target, test_X, test_y, metrics }
ML_DIR = os.path.join(os.getcwd(), "ml_models")
os.makedirs(ML_DIR, exist_ok=True)

# ------------------------ TCP Helpers ----------------------- #


def recv_all(sock, n):
    data = b""
    while len(data) < n:
        packet = sock.recv(n - len(data))
        if not packet:
            return None
        data += packet
    return data


def send_text(conn, text):
    payload = text.encode("utf-8")
    header = b"T" + struct.pack(">I", len(payload))
    conn.sendall(header + payload)


def send_image(conn, img_bytes):
    header = b"I" + struct.pack(">I", len(img_bytes))
    conn.sendall(header + img_bytes)


# ------------------------ Plotting --------------------------- #


def create_plot(df, parts):
    """Handles Matplotlib + Seaborn plot types (preserves original behavior)."""
    ptype = parts[1]
    buf = io.BytesIO()

    plt.figure(figsize=(6, 4))

    if ptype == "line" and len(parts) == 4:
        xcol, ycol = parts[2], parts[3]
        plt.plot(df[xcol], df[ycol], marker="o")
        plt.xlabel(xcol)
        plt.ylabel(ycol)
        plt.title(f"Line: {ycol} vs {xcol}")

    elif ptype == "scatter" and len(parts) == 4:
        xcol, ycol = parts[2], parts[3]
        sns.scatterplot(x=df[xcol], y=df[ycol])
        plt.xlabel(xcol)
        plt.ylabel(ycol)
        plt.title(f"Scatter: {ycol} vs {xcol}")

    elif ptype == "bar" and len(parts) == 4:
        xcol, ycol = parts[2], parts[3]
        plt.bar(df[xcol].astype(str), df[ycol])
        plt.xlabel(xcol)
        plt.ylabel(ycol)
        plt.title(f"Bar: {ycol} vs {xcol}")
        plt.xticks(rotation=45)

    elif ptype == "hist" and len(parts) == 3:
        col = parts[2]
        sns.histplot(df[col].dropna(), kde=False)
        plt.xlabel(col)
        plt.title(f"Histogram: {col}")

    elif ptype == "box" and len(parts) == 3:
        col = parts[2]
        sns.boxplot(y=df[col].dropna())
        plt.title(f"Boxplot: {col}")

    elif ptype == "violin" and len(parts) == 4:
        xcol, ycol = parts[2], parts[3]
        sns.violinplot(x=df[xcol], y=df[ycol])
        plt.title(f"Violin: {ycol} vs {xcol}")

    elif ptype == "heatmap" and len(parts) >= 3 and parts[2] == "corr":
        sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
        plt.title("Correlation Heatmap")

    elif ptype == "strip" and len(parts) == 4:
        xcol, ycol = parts[2], parts[3]
        sns.stripplot(x=df[xcol], y=df[ycol])
        plt.title(f"Strip: {ycol} vs {xcol}")

    elif ptype == "swarm" and len(parts) == 4:
        xcol, ycol = parts[2], parts[3]
        sns.swarmplot(x=df[xcol], y=df[ycol])
        plt.title(f"Swarm: {ycol} vs {xcol}")

    elif ptype == "dist" and len(parts) == 3:
        col = parts[2]
        sns.histplot(df[col].dropna(), kde=True)
        plt.title(f"Distribution: {col}")

    else:
        raise ValueError("Invalid plot command or wrong number of args")

    plt.tight_layout()
    plt.savefig(buf, format="jpeg")
    plt.close()
    buf.seek(0)
    return buf.read()


# ------------------------ Statistics --------------------------- #


def compute_stat(df, parts):
    stat_type = parts[1]

    if stat_type in ["mean", "median", "std", "var", "min", "max"]:
        col = parts[2]
        series = df[col].dropna()
        if stat_type == "mean":
            return f"MEAN:{col}:{series.mean()}"
        if stat_type == "median":
            return f"MEDIAN:{col}:{series.median()}"
        if stat_type == "std":
            return f"STD:{col}:{series.std()}"
        if stat_type == "var":
            return f"VAR:{col}:{series.var()}"
        if stat_type == "min":
            return f"MIN:{col}:{series.min()}"
        if stat_type == "max":
            return f"MAX:{col}:{series.max()}"

    elif stat_type == "corr":
        col1, col2 = parts[2], parts[3]
        return f"CORR:{col1}:{col2}:{df[col1].corr(df[col2])}"

    elif stat_type == "cov":
        col1, col2 = parts[2], parts[3]
        return f"COV:{col1}:{col2}:{df[col1].cov(df[col2])}"

    elif stat_type == "value_counts":
        col = parts[2]
        counts = df[col].value_counts().to_dict()
        return f"VALUE_COUNTS:{col}:{counts}"

    else:
        return "ERROR: unknown stat type"


# ------------------------ ML Utilities ------------------------- #


def _make_model_name(prefix, target, features, seed=None):
    safe_feats = "_".join([str(f).replace(" ", "_") for f in features])
    name = f"{prefix}_{target}_{safe_feats}"
    if seed is not None:
        name += f"_s{seed}"
    # keep name filesystem-safe
    return name.replace("/", "_").replace("\\", "_")


def _make_regression_plot(
    model, X_test, y_test, features, model_name, highlight_point=None
):
    """
    Create a regression plot with two panels:
      - Left: Actual vs Predicted (or X vs Actual + regression line for single-feature)
      - Right: Residuals histogram

    highlight_point: tuple(list_of_feature_values, predicted_value) to annotate new prediction
    Returns JPEG bytes (combined figure).
    """
    buf = io.BytesIO()
    # create a 1x2 figure
    plt.figure(figsize=(10, 4))

    # left panel: actual vs predicted (or X vs Actual + predicted line)
    ax1 = plt.subplot(1, 2, 1)
    if len(features) == 1:
        x_name = features[0]
        x_vals = X_test[x_name]
        y_true = y_test
        y_pred = model.predict(X_test)
        # scatter actual
        ax1.scatter(x_vals, y_true, label="actual")
        # sort for line
        try:
            order = np.argsort(x_vals)
            ax1.plot(x_vals.iloc[order], y_pred[order], label="pred", linewidth=2)
        except Exception:
            # fallback if x_vals not pandas Series
            order = np.argsort(np.array(x_vals))
            ax1.plot(
                np.array(x_vals)[order],
                np.array(y_pred)[order],
                label="pred",
                linewidth=2,
            )
        ax1.set_xlabel(x_name)
        ax1.set_ylabel(model._y_name if hasattr(model, "_y_name") else "y")
        ax1.set_title(f"{model_name} - Actual vs Predicted")
        ax1.legend()
    else:
        # multi-feature: predicted vs actual scatter
        y_pred = model.predict(X_test)
        ax1.scatter(y_test, y_pred, alpha=0.7)
        ax1.set_xlabel("Actual")
        ax1.set_ylabel("Predicted")
        ax1.set_title(f"{model_name} - Predicted vs Actual")
        # diagonal
        mn = min(min(y_test), min(y_pred))
        mx = max(max(y_test), max(y_pred))
        ax1.plot([mn, mx], [mn, mx], linestyle="--", color="gray")

    # annotate predicted point if provided
    if highlight_point is not None:
        vals, pred_val = highlight_point
        try:
            if len(features) == 1:
                ax1.scatter(
                    [vals[0]], [pred_val], color="red", s=80, label="pred_point"
                )
                ax1.legend()
            else:
                # mark predicted value on predicted vs actual plot at (pred, pred) to highlight
                ax1.scatter(
                    [pred_val], [pred_val], color="red", s=80, label="pred_point"
                )
                ax1.legend()
        except Exception:
            pass

    # right panel: residuals histogram (pred - actual)
    ax2 = plt.subplot(1, 2, 2)
    try:
        preds_all = model.predict(X_test)
        residuals = y_test - preds_all
        sns.histplot(residuals, kde=True, ax=ax2)
    except Exception:
        # fallback: try compute residuals more defensively
        try:
            preds_all = np.array(model.predict(X_test))
            residuals = np.array(y_test) - preds_all
            sns.histplot(residuals, kde=True, ax=ax2)
        except Exception:
            ax2.text(0.5, 0.5, "Residuals unavailable", ha="center", va="center")
    ax2.set_title("Residuals")
    ax2.set_xlabel("Residual")
    plt.tight_layout()

    plt.savefig(buf, format="jpeg")
    plt.close()
    buf.seek(0)
    return buf.read()


def ml_train_linear_regression(df, target, features, seed=None, test_size=0.2):
    if np is None or LinearRegression is None:
        raise RuntimeError("ML dependencies not installed (numpy/scikit-learn/joblib)")

    # select rows where features AND target are present
    cols = features + [target]
    sub = df[cols].dropna()
    if len(sub) < 2:
        raise ValueError("Not enough rows to train")

    X = sub[features].astype(float)
    y = sub[target].astype(float)

    rs = int(seed) if seed is not None else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=rs
    )

    t0 = time.time()
    model = LinearRegression()
    model.fit(X_train, y_train)
    train_time = time.time() - t0

    # store target name on model for nicer plot labels
    try:
        model._y_name = target
    except Exception:
        pass

    preds = model.predict(X_test)
    mse = float(mean_squared_error(y_test, preds))
    mae = float(mean_absolute_error(y_test, preds))
    r2 = float(r2_score(y_test, preds))

    model_name = _make_model_name("linreg", target, features, seed)
    model_path = os.path.join(ML_DIR, model_name + ".joblib")
    joblib.dump(model, model_path)

    ML_MODELS[model_name] = {
        "model": model,
        "features": features,
        "target": target,
        "model_path": model_path,
        "test_X": X_test,
        "test_y": y_test,
        "metrics": {"mse": mse, "mae": mae, "r2": r2, "train_time": float(train_time)},
    }

    # create regression image (actual vs predicted + residuals) combined as requested (option C)
    img_bytes = _make_regression_plot(model, X_test, y_test, features, model_name)
    return model_name, ML_MODELS[model_name]["metrics"], img_bytes


def ml_predict(model_name, values_list):
    if ML_MODELS is None or model_name not in ML_MODELS:
        raise KeyError(f"Model not found: {model_name}")
    model = ML_MODELS[model_name]["model"]
    features = ML_MODELS[model_name]["features"]
    if len(values_list) != len(features):
        raise ValueError("Feature length mismatch")
    arr = np.array(values_list, dtype=float).reshape(1, -1)
    pred = model.predict(arr)[0]

    # attempt to create a small plot highlighting the predicted point
    img_bytes = None
    try:
        test_X = ML_MODELS[model_name].get("test_X")
        test_y = ML_MODELS[model_name].get("test_y")
        if test_X is not None and test_y is not None:
            img_bytes = _make_regression_plot(
                model,
                test_X,
                test_y,
                features,
                model_name,
                highlight_point=(values_list, float(pred)),
            )
    except Exception:
        img_bytes = None

    return float(pred), img_bytes


def ml_score(model_name, metric="mse"):
    if model_name not in ML_MODELS:
        raise KeyError(f"Model not found: {model_name}")
    m = ML_MODELS[model_name]
    preds = m["model"].predict(m["test_X"])
    y_true = m["test_y"]
    if metric == "mse":
        val = float(mean_squared_error(y_true, preds))
    elif metric == "mae":
        val = float(mean_absolute_error(y_true, preds))
    elif metric == "r2":
        val = float(r2_score(y_true, preds))
    else:
        raise ValueError("Unknown metric")

    # also create residuals histogram image
    residuals = y_true - preds
    buf = io.BytesIO()
    plt.figure(figsize=(6, 4))
    sns.histplot(residuals, kde=True)
    plt.title(f"{model_name} Residuals")
    plt.xlabel("Residual")
    plt.tight_layout()
    plt.savefig(buf, format="jpeg")
    plt.close()
    buf.seek(0)
    return val, buf.read()


def ml_kmeans(df, n_clusters, cols):
    if np is None or KMeans is None:
        raise RuntimeError("ML dependencies not installed (numpy/scikit-learn)")

    X = df[cols].dropna()
    if len(X) < n_clusters:
        raise ValueError("Not enough points for k clusters")
    model = KMeans(n_clusters=n_clusters, random_state=0)
    labels = model.fit_predict(X)
    inertia = float(model.inertia_)

    buf = None
    if len(cols) == 2:
        plt.figure(figsize=(6, 4))
        plt.scatter(X[cols[0]], X[cols[1]], c=labels, cmap="tab10")
        plt.xlabel(cols[0])
        plt.ylabel(cols[1])
        plt.title(f"KMeans k={n_clusters}")
        plt.tight_layout()
        buf = io.BytesIO()
        plt.savefig(buf, format="jpeg")
        plt.close()
        buf.seek(0)

    counts = dict(pd.Series(labels).value_counts().sort_index().to_dict())
    return counts, inertia, (buf.read() if buf is not None else None)


# ------------------------ Client Handler ----------------------- #


def handle_client(conn, addr):
    global DATA_DF
    print(f"[+] Connection from {addr}")

    try:
        while True:
            header = recv_all(conn, 4)
            if not header:
                break

            length = struct.unpack(">I", header)[0]
            body = recv_all(conn, length)
            if body is None:
                break

            cmd = body.decode("utf-8").strip()
            print(f"[cmd] {cmd}")

            if cmd == "exit":
                send_text(conn, "OK: server exiting")
                # graceful shutdown of process (will kill server)
                os._exit(0)

            parts = cmd.split(":")

            # ------------------- LOAD CSV --------------------
            if parts[0] == "load":
                try:
                    path = parts[1]
                except IndexError:
                    send_text(conn, "ERROR: load requires a path")
                    continue
                if not os.path.isabs(path):
                    path = os.path.join(os.getcwd(), path)
                try:
                    with DATA_LOCK:
                        DATA_DF = pd.read_csv(path)
                    send_text(
                        conn,
                        f"OK: loaded {path} rows={len(DATA_DF)} cols={list(DATA_DF.columns)}",
                    )
                except Exception as e:
                    send_text(conn, f"ERROR: load failed: {e}")

            # ------------------- STATISTICS -------------------
            elif parts[0] == "stat":
                if DATA_DF is None:
                    send_text(conn, "ERROR: no dataset loaded")
                else:
                    try:
                        result = compute_stat(DATA_DF, parts)
                        send_text(conn, result)
                    except Exception as e:
                        send_text(conn, f"ERROR: stat failed: {e}")

            # ------------------- PLOT -------------------------
            elif parts[0] == "plot":
                if DATA_DF is None:
                    send_text(conn, "ERROR: no dataset loaded")
                else:
                    try:
                        img = create_plot(DATA_DF, parts)
                        send_image(conn, img)
                    except Exception as e:
                        send_text(conn, f"ERROR plotting: {e}")

            # ------------------- ML ---------------------------
            elif parts[0] == "ml":
                if DATA_DF is None:
                    send_text(conn, "ERROR: no dataset loaded")
                    continue

                try:
                    sub = parts[1]
                except IndexError:
                    send_text(conn, "ERROR: ml requires a subcommand")
                    continue

                try:
                    if sub == "train_linear_regression":
                        # ml:train_linear_regression:<target>:<feat1,feat2,...>[:seed=42]
                        if len(parts) < 4:
                            send_text(
                                conn, "ERROR: ml train requires target and features"
                            )
                            continue
                        target = parts[2]
                        features = parts[3].split(",")
                        seed = None
                        if len(parts) >= 5 and parts[4].startswith("seed="):
                            try:
                                seed = int(parts[4].split("=", 1)[1])
                            except Exception:
                                seed = None
                        model_name, metrics, img_bytes = ml_train_linear_regression(
                            DATA_DF, target, features, seed=seed
                        )
                        send_text(conn, f"ML_TRAINED:{model_name}:{metrics}")
                        if img_bytes:
                            send_image(conn, img_bytes)

                    elif sub == "predict":
                        # ml:predict:<model_name>:<v1,v2,...>
                        if len(parts) < 3:
                            send_text(conn, "ERROR: ml predict requires model name")
                            continue
                        model_name = parts[2]
                        vals = []
                        if len(parts) >= 4 and parts[3].strip() != "":
                            vals = [float(x) for x in parts[3].split(",")]
                        pred, img_bytes = ml_predict(model_name, vals)
                        send_text(conn, f"ML_PRED:{model_name}:{pred}")
                        if img_bytes:
                            send_image(conn, img_bytes)

                    elif sub == "score":
                        # ml:score:<model_name>:<metric>
                        if len(parts) < 3:
                            send_text(conn, "ERROR: ml score requires model name")
                            continue
                        model_name = parts[2]
                        metric = parts[3] if len(parts) >= 4 else "mse"
                        val, img_bytes = ml_score(model_name, metric=metric)
                        send_text(conn, f"ML_SCORE:{model_name}:{metric}:{val}")
                        if img_bytes:
                            send_image(conn, img_bytes)

                    elif sub == "kmeans":
                        # ml:kmeans:<n_clusters>:<col1,col2,...>
                        if len(parts) < 4:
                            send_text(
                                conn, "ERROR: ml kmeans requires n_clusters and cols"
                            )
                            continue
                        n_clusters = int(parts[2])
                        cols = parts[3].split(",")
                        counts, inertia, img_bytes = ml_kmeans(
                            DATA_DF, n_clusters, cols
                        )
                        send_text(conn, f"ML_KMEANS:counts={counts}:inertia={inertia}")
                        if img_bytes:
                            send_image(conn, img_bytes)
                    else:
                        send_text(conn, "ERROR: unknown ml command")
                except Exception as e:
                    tb = traceback.format_exc()
                    send_text(conn, f"ERROR ML failed: {e}\n{tb}")

            else:
                send_text(conn, "ERROR: unknown command")

    finally:
        conn.close()
        print(f"[-] Connection closed {addr}")


# ------------------------ Server Launcher ----------------------- #


def start_server():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((HOST, PORT))
        s.listen(5)
        print(f"[+] Server listening on {HOST}:{PORT}")
        while True:
            conn, addr = s.accept()
            threading.Thread(
                target=handle_client, args=(conn, addr), daemon=True
            ).start()


if __name__ == "__main__":
    start_server()
if __name__ == "__main__":
    start_server()
    start_server()
    start_server()
