output "bucket" {
  description = "Bucket for inputs (input/) and results (output/)."
  value       = google_storage_bucket.work.name
}

output "repository" {
  description = "Where images are pushed to and pulled from."
  value       = local.repository
}

output "machine" {
  description = "Name of the machine, if it exists."
  value       = one(google_compute_instance.machine[*].name)
}
