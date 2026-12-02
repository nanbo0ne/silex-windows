param([string]$PidList = '0')
$ErrorActionPreference = 'Stop'
$accepted = $PidList -split ',' | ForEach-Object { "pid_$($_)_" }
$rows = (Get-Counter -ErrorAction SilentlyContinue -Counter '\GPU Adapter Memory(*)\Dedicated Usage','\GPU Process Memory(*)\Dedicated Usage').CounterSamples
$adapters = @()
$processes = @()
foreach ($row in $rows) {
    if ($row.Status -ne 0) { continue }
    if ($row.InstanceName -like 'luid_*') {
        $adapters += @{name=$row.InstanceName;value=[long]$row.CookedValue}
    } elseif ($row.InstanceName -match '^pid_\d+_') {
        $prefix = $Matches[0]
        if ($accepted -contains $prefix) {
            $processes += @{name=$row.InstanceName;value=[long]$row.CookedValue}
        }
    }
}
@{adapters=$adapters;processes=$processes} | ConvertTo-Json -Depth 3 -Compress
