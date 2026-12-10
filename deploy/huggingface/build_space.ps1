<#
Builds a folder that can be pushed as a Hugging Face Space (Docker SDK).

  .\deploy\huggingface\build_space.ps1                       # app without the CTC checkpoints
  .\deploy\huggingface\build_space.ps1 -IncludeCheckpoints   # also copy both best.pt files

Output: deploy\huggingface\dist (not committed). Push it to the Space repo with git.
A public Space lets anyone download included checkpoints: include them only with the team's consent.
#>
param([switch]$IncludeCheckpoints)
$ErrorActionPreference = "Stop"
$root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$here = $PSScriptRoot
$dist = Join-Path $here "dist"
if (Test-Path $dist) { Remove-Item $dist -Recurse -Force }
New-Item -ItemType Directory $dist | Out-Null

foreach ($d in "app", "src", "config") {
    Copy-Item (Join-Path $root $d) (Join-Path $dist $d) -Recurse
}
Get-ChildItem $dist -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force
Copy-Item (Join-Path $here "Dockerfile") $dist
Copy-Item (Join-Path $here "requirements-space.txt") $dist
Copy-Item (Join-Path $here "SPACE_README.md") (Join-Path $dist "README.md")

if ($IncludeCheckpoints) {
    foreach ($m in "custom_cnn_bilstm_ctc", "custom_cnn_bilstm_ctc_aug") {
        $src = Join-Path $root "output\models\$m\best.pt"
        if (Test-Path $src) {
            $dst = Join-Path $dist "output\models\$m"
            New-Item -ItemType Directory $dst -Force | Out-Null
            Copy-Item $src $dst
        } else { Write-Warning "Missing $src (that model will show as unavailable)" }
    }
    # checkpoints are binary: Spaces need them tracked with Git LFS
    Set-Content (Join-Path $dist ".gitattributes") "*.pt filter=lfs diff=lfs merge=lfs -text" -Encoding ascii
}
Write-Host "Space folder ready: $dist"
