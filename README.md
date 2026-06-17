# Lesson 8-9 — Трекінг ML-експериментів (MLflow + Prometheus PushGateway)

ДЗ: серія ML-експериментів з трекінгом у **MLflow**, вибором кращої моделі та
виводом метрик у **Grafana** через **Prometheus PushGateway**. Уся інфраструктура —
декларативно через **ArgoCD**.

## Архітектура

```
EKS (mlops-eks)
├── ArgoCD (infra-tools)
│     ├─ minio            → ns application  (S3-сховище артефактів, bucket mlflow-artifacts)
│     ├─ mlflow-postgres  → ns application  (backend store метаданих)
│     ├─ mlflow           → ns application  (Tracking Server, ClusterIP:5000)
│     ├─ pushgateway      → ns monitoring   (ClusterIP:9091)
│     └─ prometheus-operator → ns monitoring (Prometheus + Grafana, Тема 8)
└── train_and_push.py (локально) → MLflow + PushGateway → Prometheus → Grafana
```

## Структура

```
lesson-8-9/
├── argocd/applications/
│   ├── minio.yaml            # MinIO (bucket mlflow-artifacts)
│   ├── postgres.yaml         # PostgreSQL (db mlflow)
│   ├── mlflow.yaml           # MLflow Tracking Server (ClusterIP:5000)
│   ├── pushgateway.yaml      # Prometheus PushGateway (ClusterIP:9091)
│   └── prometheus-operator.yaml  # kube-prometheus-stack (Prometheus+Grafana)
├── experiments/
│   ├── train_and_push.py     # серія тренувань + MLflow + push у PushGateway
│   ├── requirements.txt
│   └── .env.example
├── best_model/               # найкраща модель (зʼявляється після запуску)
└── README.md
```

## 1. Розгортання інфраструктури (ArgoCD)

ArgoCD уже в кластері (`infra-tools`). Застосувати всі застосунки:

```bash
kubectl apply -f argocd/applications/
```

Перевірити, що все Synced/Healthy і поди піднялись:

```bash
kubectl get applications -n infra-tools
kubectl get pods -n application      # minio, mlflow, mlflow-postgres
kubectl get pods -n monitoring       # pushgateway, prometheus, grafana
```

## 2. Port-forward до сервісів

```bash
kubectl port-forward -n application svc/mlflow 5000:5000 &
kubectl port-forward -n application svc/minio 9000:9000 &
kubectl port-forward -n monitoring svc/pushgateway-prometheus-pushgateway 9091:9091 &
```

- MLflow UI → http://localhost:5000
- MinIO  → http://localhost:9000
- PushGateway → http://localhost:9091

## 3. Запуск експериментів

```bash
cd experiments
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # значення вже відповідають конфігам кластера
python train_and_push.py
```

Скрипт: тренує серію моделей (Iris, різні `learning_rate`/`epochs`), логує
параметри/метрики/модель у MLflow, пушить `mlflow_accuracy` та `mlflow_loss`
у PushGateway (мітка `run_id`), знаходить найкращий запуск і копіює модель у
`best_model/`.

## 4. Перевірка метрик у Grafana

```bash
kubectl port-forward -n monitoring svc/monitoring-grafana 3000:80 &
# логін admin / prom-operator
```

Grafana → **Explore** → джерело **Prometheus** → запит:

```promql
mlflow_accuracy
mlflow_loss
```

Побачите по серії на кожен `run_id`.

## Скриншоти

| MLflow UI (експерименти) | Grafana Explore (метрики) |
|---|---|
| ![mlflow](screenshots/01-mlflow-ui.png) | ![grafana](screenshots/02-grafana-metrics.png) |

## ⚠️ Вартість і прибирання

Усе працює на EKS (~$3.6/день). Після перевірки:

```bash
kubectl delete -f argocd/applications/
cd ../lesson-7/terraform/argocd && terraform destroy        # ArgoCD
cd ../../../lesson-5-6 && terraform destroy -var cpu_instance_type=t3.medium -var gpu_instance_type=t3.medium
```
