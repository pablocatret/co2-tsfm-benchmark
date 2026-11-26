param(
    [Parameter(Mandatory = $true)][string]$Path,
    [Parameter(Mandatory = $true)][ValidateSet('GET', 'POST')][string]$Method
)

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$apiKey = $env:TSFM_API_KEY
$headers = @{ Accept = 'application/json' }
if ($apiKey) { $headers.Authorization = "Bearer $apiKey" }
$uri = 'https://api.tsfm.ai' + $Path

try {
    if ($Method -eq 'POST') {
        $requestBody = [Console]::In.ReadToEnd()
        $response = Invoke-RestMethod -Uri $uri -Method Post -Headers $headers `
            -ContentType 'application/json' -Body $requestBody
    } else {
        $response = Invoke-RestMethod -Uri $uri -Method Get -Headers $headers
    }
    ConvertTo-Json -InputObject $response -Depth 100 -Compress
} catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    exit 2
}
