$ErrorActionPreference = 'Stop'
try {
  & "$PSScriptRoot\open-lecture1.ps1" -NoOpen
  Start-Process 'http://127.0.0.1:8000/'
} catch {
  Write-Warning "Course server unavailable. Opening the offline Lecture 1 slides."
  Start-Process (Join-Path $PSScriptRoot 'lecture-1-opening.html')
}
