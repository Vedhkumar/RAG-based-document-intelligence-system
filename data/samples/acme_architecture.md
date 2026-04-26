# Acme Corp — Technical Architecture Overview

## Microservices Platform

Acme's platform is built on a microservices architecture deployed on
Kubernetes (EKS). Key services include:

| Service              | Language | Purpose                          |
|----------------------|----------|----------------------------------|
| api-gateway          | Go       | Request routing & rate limiting   |
| user-service         | Python   | Authentication & user management |
| document-service     | Python   | Document ingestion & storage     |
| search-service       | Python   | Vector search (FAISS-backed)     |
| notification-service | Node.js  | Email & push notifications       |

## Infrastructure

- **Compute**: AWS EKS (Kubernetes 1.29) with managed node groups.
- **Storage**: Amazon S3 for document blobs, RDS PostgreSQL for metadata.
- **Search**: Self-hosted FAISS indexes running on GPU instances.
- **CI/CD**: GitHub Actions → ArgoCD for GitOps-driven deployments.
- **Monitoring**: Prometheus + Grafana + PagerDuty for alerting.

## SLA Targets

- API availability: 99.95%
- P95 latency for search queries: < 200 ms
- Document ingestion throughput: ≥ 500 documents/minute
- RPO: 1 hour, RTO: 4 hours

## Data Pipeline

1. Documents uploaded via the REST API are stored in S3.
2. An async worker reads new objects from an SQS queue, extracts text
   (PDF/DOCX/TXT), chunks it, and generates embeddings.
3. Embeddings are inserted into the FAISS index; metadata goes to PostgreSQL.
4. The search-service queries FAISS at read time and joins results with
   metadata for the response.

## Security

- All inter-service communication uses mutual TLS (mTLS).
- Secrets are stored in AWS Secrets Manager and injected via Kubernetes
  external-secrets-operator.
- SOC 2 Type II certified since 2022.
