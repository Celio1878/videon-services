locals {
  repositories = {
    services = {
      name        = "videon-services"
      description = "Local-first FastAPI + SQLite WAL + FFmpeg NVENC AI Video Editing & Post-Production Studio."
      topics      = ["videon", "aldeon", "fastapi", "local-ai", "ffmpeg", "ollama", "faster-whisper", "opentimelineio"]
    }
  }

  protected_branches = ["main", "develop"]

  labels = {
    security    = { color = "b60205", description = "Security hardening or vulnerability report" }
    reliability = { color = "0e8a16", description = "Reliability, backups, and fault tolerance" }
    ai-pipeline = { color = "1d76db", description = "Local STT, Vision, Ollama Director, and AI extras" }
    video-nle   = { color = "d97706", description = "FFmpeg 1440p60 mastering and Open NLE export" }
  }

  repo_branches = merge([
    for repo_key, repo in local.repositories : {
      for branch in local.protected_branches :
      "${repo_key}-${branch}" => {
        repo_key = repo_key
        branch   = branch
      }
    }
  ]...)

  repo_labels = merge([
    for repo_key, repo in local.repositories : {
      for label_key, label in local.labels :
      "${repo_key}-${label_key}" => {
        repo_key    = repo_key
        name        = label_key
        color       = label.color
        description = label.description
      }
    }
  ]...)
}

resource "github_repository" "videon" {
  for_each = local.repositories

  name                   = each.value.name
  description            = each.value.description
  visibility             = "public"
  has_issues             = true
  has_discussions        = false
  has_projects           = false
  has_wiki               = false
  allow_merge_commit     = true
  allow_squash_merge     = true
  allow_rebase_merge     = true
  delete_branch_on_merge = true
  vulnerability_alerts   = true
  topics                 = each.value.topics

  security_and_analysis {
    secret_scanning {
      status = "enabled"
    }
    secret_scanning_push_protection {
      status = "enabled"
    }
  }
}

resource "github_branch_protection" "protected" {
  for_each = local.repo_branches

  repository_id  = github_repository.videon[each.value.repo_key].node_id
  pattern        = each.value.branch
  enforce_admins = false

  required_status_checks {
    strict   = true
    contexts = ["ci", "gitleaks"]
  }
}

resource "github_issue_label" "standard" {
  for_each = local.repo_labels

  repository  = github_repository.videon[each.value.repo_key].name
  name        = each.value.name
  color       = each.value.color
  description = each.value.description
}
