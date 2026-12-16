terraform {
  required_version = ">= 1.9"

  required_providers {
    google = {
      source = "hashicorp/google"
      # The exact version is recorded in .terraform.lock.hcl, which is committed.
      version = ">= 6.0"
    }
  }

  # State stays in a local file that git ignores: one person brings this stack up for an
  # afternoon and tears it down again. A stack that outlives a session, or that several
  # people apply, belongs in a remote backend with locking.
}

provider "google" {
  project = var.project
  region  = var.region
  zone    = var.zone
}
