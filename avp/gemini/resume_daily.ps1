# Daily resume of the EgoMemReason AVP run on Gemini, started by the Task Scheduler task
# "EgoMemReason AVP Gemini resume" (08:15 every day; Gemini's free-tier daily quota resets at
# midnight Pacific = 08:00 GMT). egomem_avp_gemini.py runs until the daily quota stops it
# (exit 3); once all 500 questions are answered (exit 0) this removes its own task.
# Each start and exit is logged to <run>\logs\scheduler.log; the run's own log is next to it.

$TaskName = 'EgoMemReason AVP Gemini resume'
$here = $PSScriptRoot
$log = Join-Path $here '..\results\egomem\avp-gemini-3.5-flash-lite\logs\scheduler.log'
New-Item -ItemType Directory -Force -Path (Split-Path $log) | Out-Null

function Write-RunLog([string]$msg) {
    Add-Content -Path $log -Value ('{0:yyyy-MM-dd HH:mm:ss} {1}' -f (Get-Date), $msg)
}

Write-RunLog 'start'
Set-Location $here
# Output goes to the run's own log (logs\<timestamp>.log), so the console copy is discarded.
& (Join-Path $here '.venv\Scripts\python.exe') -X utf8 egomem_avp_gemini.py --workers 4 | Out-Null
$code = $LASTEXITCODE
Write-RunLog "exit $code (0 = all 500 answered, 3 = daily quota reached, 1 = some questions failed)"

if ($code -eq 0) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-RunLog "all 500 answered: removed the scheduled task '$TaskName'"
}
exit $code
