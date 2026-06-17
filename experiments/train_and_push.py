"""
train_and_push.py — серія ML-експериментів з трекінгом у MLflow і
пушем ключових метрик (accuracy, loss) у Prometheus PushGateway.

Запуск (локально, через port-forward до сервісів у кластері):
    kubectl port-forward -n application svc/mlflow 5000:5000
    kubectl port-forward -n application svc/minio 9000:9000
    kubectl port-forward -n monitoring svc/pushgateway-prometheus-pushgateway 9091:9091
    python train_and_push.py
"""
import os
import shutil

from dotenv import load_dotenv

load_dotenv()

import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, log_loss
from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
PUSHGATEWAY_URL = os.environ.get("PUSHGATEWAY_URL", "http://localhost:9091")
EXPERIMENT_NAME = "Iris Classification"
BEST_MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "best_model")

# Сітка гіперпараметрів для серії запусків
PARAM_GRID = [
    {"learning_rate": 0.001, "epochs": 50},
    {"learning_rate": 0.01, "epochs": 100},
    {"learning_rate": 0.05, "epochs": 300},
    {"learning_rate": 0.1, "epochs": 500},
]


def main():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    # Один реєстр Prometheus — серії з міткою run_id для кожного запуску
    registry = CollectorRegistry()
    acc_gauge = Gauge("mlflow_accuracy", "Model accuracy per run", ["run_id"], registry=registry)
    loss_gauge = Gauge("mlflow_loss", "Model log-loss per run", ["run_id"], registry=registry)

    best = {"accuracy": -1.0, "run_id": None, "model": None, "params": None}

    for params in PARAM_GRID:
        lr = params["learning_rate"]
        epochs = params["epochs"]

        with mlflow.start_run() as run:
            run_id = run.info.run_id

            # --- параметри ---
            mlflow.log_param("learning_rate", lr)
            mlflow.log_param("epochs", epochs)
            mlflow.log_param("model", "SGDClassifier")

            # --- тренування ---
            model = make_pipeline(
                StandardScaler(),
                SGDClassifier(
                    loss="log_loss",
                    learning_rate="constant",
                    eta0=lr,
                    max_iter=epochs,
                    random_state=42,
                ),
            )
            model.fit(X_train, y_train)

            # --- метрики ---
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)
            acc = accuracy_score(y_test, y_pred)
            loss = log_loss(y_test, y_proba, labels=[0, 1, 2])

            mlflow.log_metric("accuracy", acc)
            mlflow.log_metric("loss", loss)

            # --- модель як артефакт (зберігається у MinIO/S3) ---
            mlflow.sklearn.log_model(model, "model")

            # --- пуш у PushGateway з міткою run_id ---
            acc_gauge.labels(run_id=run_id).set(acc)
            loss_gauge.labels(run_id=run_id).set(loss)
            push_to_gateway(PUSHGATEWAY_URL, job="mlflow_experiment", registry=registry)

            print(
                f"run={run_id[:8]} lr={lr:<5} epochs={epochs:<4} "
                f"accuracy={acc:.4f} loss={loss:.4f}"
            )

            if acc > best["accuracy"]:
                best = {"accuracy": acc, "run_id": run_id, "model": model, "params": params}

    # --- найкраща модель → локальна директорія best_model/ ---
    best_dir = os.path.abspath(BEST_MODEL_DIR)
    if os.path.isdir(best_dir):
        shutil.rmtree(best_dir)
    mlflow.sklearn.save_model(best["model"], best_dir)

    print("\n=== Найкращий запуск ===")
    print(f"run_id   : {best['run_id']}")
    print(f"params   : {best['params']}")
    print(f"accuracy : {best['accuracy']:.4f}")
    print(f"saved to : {best_dir}")
    print("\nМетрики надіслано в PushGateway (mlflow_accuracy, mlflow_loss).")


if __name__ == "__main__":
    main()
