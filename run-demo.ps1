$ErrorActionPreference = "Stop"

$names = @("PI_RFID_READER", "PI_CAMERA", "PI_FACE_ENGINE")
$previous = @{}
foreach ($name in $names) {
    $previous[$name] = [Environment]::GetEnvironmentVariable($name, "Process")
}
$originalLocation = Get-Location
$exitCode = 0

try {
    # Resolve paths from this script so it can be launched from any PowerShell folder.
    Set-Location $PSScriptRoot

    # Keep demo overrides temporary so later launches use production defaults again.
    $env:PI_RFID_READER = "mock"
    $env:PI_CAMERA = "opencv"
    $env:PI_FACE_ENGINE = "opencv"

    python -m pi_face_verify.app
    $exitCode = $LASTEXITCODE
}
finally {
    foreach ($name in $names) {
        if ($null -eq $previous[$name]) {
            Remove-Item "Env:$name" -ErrorAction SilentlyContinue
        } else {
            [Environment]::SetEnvironmentVariable($name, $previous[$name], "Process")
        }
    }
    Set-Location $originalLocation
}

if ($exitCode -ne 0) {
    exit $exitCode
}
