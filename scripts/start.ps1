# Starts the server in a minimized window and opens the dashboard once it is ready.
. (Join-Path $PSScriptRoot 'common.ps1')
$h = Get-Health
if ($h -eq '200') { 'Ornith is already running.'; Start-Process "$url/"; exit 0 }
$p = $null
if ($h -eq '503') { 'Ornith is loading ...' }
elseif (Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue) { "Port $port is used by another program."; exit 1 }
else {
  $p = Start-Process $inst.python "-u -X utf8 ornith_serve.py --port $port" -WorkingDirectory $root -WindowStyle Minimized -PassThru
  'Ornith is loading (about 25 seconds) ...'
}
$end = (Get-Date).AddMinutes(5)
while ((Get-Date) -lt $end) {
  Start-Sleep 1
  if ((Get-Health) -eq '200') { "Ready: $url/"; Start-Process "$url/"; exit 0 }
  if ($p -and $p.HasExited) { break }
}
"Ornith did not start. To see why, run this in a terminal:`n  & `"$($inst.python)`" `"$(Join-Path $root 'ornith_serve.py')`""
exit 1
