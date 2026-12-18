variable "github_owner" {
  type        = string
  description = "GitHub organization or user owning the public VideOn services repository."
  default     = "Celio1878"
}

variable "enable_free_cloud" {
  type        = bool
  description = "Reserved toggle for optional 100% free-tier cloud resources (remains false for local-first mode)."
  default     = false
}
