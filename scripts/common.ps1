# shared by start.ps1, stop.ps1 and dashboard.ps1
$root = Split-Path $PSScriptRoot
$inst = Get-Content (Join-Path $root 'install.json') -Raw -ErrorAction Stop | ConvertFrom-Json
$port = if ($inst.port) { [int]$inst.port } else { 8000 }
$url = "http://127.0.0.1:$port"
function Get-Health { [string](curl.exe -s -m 5 -o NUL -w '%{http_code}' "$url/health") }
