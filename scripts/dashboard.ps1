# Opens the dashboard. When the server is off, it offers to start it.
. (Join-Path $PSScriptRoot 'common.ps1')
if ((Get-Health) -ne '000') { Start-Process "$url/"; exit 0 }
'The Ornith server is off.'
if ((Read-Host 'Start it now? (y/n)') -match '^[yj]') { & (Join-Path $PSScriptRoot 'start.ps1'); exit $LASTEXITCODE }
