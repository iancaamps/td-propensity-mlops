terraform {
  required_version = ">= 1.5"
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 6.0"
    }
  }
}
provider "google" {
  project = var.project_id
  region  = var.region
}
variable "project_id" { type = string }
variable "region" {
  type    = string
  default = "asia-southeast1"
}
variable "bucket_name" { type = string }
resource "google_project_service" "apis" {
  for_each = toset(["aiplatform.googleapis.com", "artifactregistry.googleapis.com", "storage.googleapis.com", "iam.googleapis.com"])
  service = each.value
  disable_on_destroy = false
}
resource "google_storage_bucket" "artifacts" {
  name = var.bucket_name
  location = var.region
  uniform_bucket_level_access = true
  public_access_prevention = "enforced"
  versioning { enabled = true }
  depends_on = [google_project_service.apis]
}
resource "google_artifact_registry_repository" "images" {
  location = var.region
  repository_id = "td-models"
  format = "DOCKER"
  depends_on = [google_project_service.apis]
}
resource "google_service_account" "worker" {
  account_id = "td-model-worker"
  depends_on = [google_project_service.apis]
}
resource "google_storage_bucket_iam_member" "worker" {
  bucket = google_storage_bucket.artifacts.name
  role = "roles/storage.objectUser"
  member = "serviceAccount:${google_service_account.worker.email}"
}
resource "google_project_iam_member" "vertex" {
  project = var.project_id
  role = "roles/aiplatform.user"
  member = "serviceAccount:${google_service_account.worker.email}"
}
output "bucket" { value = google_storage_bucket.artifacts.name }
output "worker" { value = google_service_account.worker.email }
