# Stops the server cleanly: sends Ctrl+C to its console so it can finish snapshot writes.
param([int]$CtrlC = 0)
if ($CtrlC) {   # helper process: leave our own console, join the server's, send Ctrl+C there
  $k = Add-Type -Name K -Namespace W -PassThru -MemberDefinition @'
[DllImport("kernel32.dll")] public static extern bool FreeConsole();
[DllImport("kernel32.dll")] public static extern bool AttachConsole(uint pid);
[DllImport("kernel32.dll")] public static extern bool SetConsoleCtrlHandler(IntPtr h, bool add);
[DllImport("kernel32.dll")] public static extern bool GenerateConsoleCtrlEvent(uint ev, uint group);
'@
  [void]$k::FreeConsole()
  if (-not $k::AttachConsole($CtrlC)) { exit 1 }
  [void]$k::SetConsoleCtrlHandler([IntPtr]::Zero, $true)
  [void]$k::GenerateConsoleCtrlEvent(0, 0)
  Start-Sleep -Milliseconds 500
  exit 0
}
. (Join-Path $PSScriptRoot 'common.ps1')
$c = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $c) { 'Ornith is not running.'; exit 0 }
$id = $c.OwningProcess
if ((Get-CimInstance Win32_Process -Filter "ProcessId=$id").CommandLine -notmatch 'ornith_serve\.py') { "Another program uses port $port, nothing was stopped."; exit 1 }
$p = Get-Process -Id $id
'Stopping Ornith (it saves the conversations first) ...'
Start-Process powershell -WindowStyle Hidden -Wait -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File `"$PSCommandPath`" -CtrlC $id"
if ($p.WaitForExit(60000)) { 'Ornith has stopped.'; exit 0 }
if ((Read-Host 'No reaction after 60 s. Force it to stop? (y/n)') -match '^[yj]') { Stop-Process -Id $id -Force; 'Stopped.' }
