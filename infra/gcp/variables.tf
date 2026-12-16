variable "project" {
  description = "Id of the Google Cloud project everything is created in."
  type        = string
}

variable "region" {
  description = "Region of the bucket and of the image repository."
  type        = string
  default     = "us-central1"
}

variable "zone" {
  description = "Zone of the machine; the subnet is made in its region. It needs L4 capacity and quota, and reading from a bucket in another region is billed as transfer between regions."
  type        = string
  default     = "us-central1-a"
}

variable "name" {
  description = "Prefix of every resource, so that one listing by prefix shows what this stack left behind."
  type        = string
  default     = "dsm-batch"
}

variable "run_machine" {
  description = "Whether the machine exists. False leaves only what an upload needs: bucket and repository."
  type        = bool
  default     = false
}

variable "machine_type" {
  description = "Machine type; the G2 family carries L4 GPUs."
  type        = string
  default     = "g2-standard-8"
}

variable "spot" {
  description = "Run on spot capacity: cheaper, and the provider may stop the machine at any time."
  type        = bool
  default     = true
}

variable "disk_gb" {
  description = "Size of the SSD boot disk, which also holds the unpacked images and the stores."
  type        = number
  default     = 150
}

variable "boot_image" {
  description = "Boot image: one with the NVIDIA driver installed."
  type        = string
  default     = "projects/deeplearning-platform-release/global/images/family/common-cu129-ubuntu-2404-nvidia-580"
}

variable "tasks" {
  description = "What the machine does after it boots, in order: any of probe, embed, bench. Empty: nothing, and it turns itself off unless power_off_when_done is false."
  type        = string
  default     = ""
}

variable "pipeline_image" {
  description = "Image of the embedding job, with its digest."
  type        = string
  default     = ""
}

variable "bench_image" {
  description = "Image of the throughput measurement, with its digest."
  type        = string
  default     = ""
}

variable "roles" {
  description = "Data roles the embedding job embeds, separated by spaces."
  type        = string
  default     = "dev probe_train test"
}

variable "workers" {
  description = "Image-decoding processes of a job; at most the virtual CPUs of the machine."
  type        = number
  default     = 8
}

variable "power_off_when_done" {
  description = "Stop the machine once every task has finished and its results are in the bucket."
  type        = bool
  default     = true
}

variable "max_minutes" {
  description = "After this many minutes from a boot the machine turns itself off whatever it is doing, unless power_off_when_done is false: the limit on what a hung step can cost."
  type        = number
  default     = 360
}
