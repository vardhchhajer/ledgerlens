# Push script for Jheel (Teammate 2)
param(
    [string]$RepoUrl = ""
)

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "  LedgerLens Git Push Utility - Jheel (Teammate 2)" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

# Set local Git author credentials for this repo
git config user.name "Jheel"
git config user.email "jheel@users.noreply.github.com"

Write-Host "Local Git user configured as: Jheel <jheel@users.noreply.github.com>" -ForegroundColor Green

if (-not $RepoUrl) {
    $currentRemote = git remote get-url origin 2>$null
    if ($currentRemote) {
        $useExisting = Read-Host "Existing remote found ($currentRemote). Use this remote? (Y/n)"
        if ($useExisting -ne "n" -and $useExisting -ne "N") {
            $RepoUrl = $currentRemote
        }
    }
}

if (-not $RepoUrl) {
    $RepoUrl = Read-Host "Enter your GitHub repository URL (e.g. https://github.com/username/repo.git)"
}

if (-not $RepoUrl) {
    Write-Host "No repository URL provided. Aborting." -ForegroundColor Red
    exit 1
}

# Ensure remote is set
git remote remove origin 2>$null
git remote add origin $RepoUrl

Write-Host "Pushing code to GitHub repository: $RepoUrl" -ForegroundColor Yellow

# Ensure default branch is main
git branch -M main

# Push main branch
git push -u origin main

if ($LASTEXITCODE -eq 0) {
    Write-Host "==========================================================" -ForegroundColor Green
    Write-Host "SUCCESS: Code pushed to GitHub successfully by Jheel!" -ForegroundColor Green
    Write-Host "==========================================================" -ForegroundColor Green
} else {
    Write-Host "Push failed. If the remote repository already contains commits, you may need to force push or pull first." -ForegroundColor Red
}
