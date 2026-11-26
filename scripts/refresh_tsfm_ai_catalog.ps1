$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$registryPath = Join-Path $root 'configs\model_registry.yaml'
$snapshotPath = Join-Path $root 'data\derived\tsfm_ai_catalog_snapshot.json'
$registryText = Get-Content -LiteralPath $registryPath -Raw
$matches = [regex]::Matches($registryText, '(?m)^\s+api_model_id:\s*(?<id>[^\s#]+)\s*$')
$apiIds = @($matches | ForEach-Object { $_.Groups['id'].Value } | Select-Object -Unique)
if ($apiIds.Count -lt 5) { throw 'The registry must contain all five primary TSFM.ai API IDs.' }

$details = [ordered]@{}
foreach ($apiId in $apiIds) {
    $encoded = [uri]::EscapeDataString($apiId)
    $response = Invoke-RestMethod -Uri "https://api.tsfm.ai/api/models/$encoded" -Method Get
    $model = $response.model
    if ($model.id -cne $apiId) { throw "Catalog ID mismatch for $apiId" }
    $details[$apiId] = $model
}

$snapshot = [ordered]@{
    captured_utc = [DateTime]::UtcNow.ToString('o')
    provider = 'tsfm.ai'
    api_origin = 'https://api.tsfm.ai'
    source = 'GET /api/models/{modelId}; one public model detail per registered API ID; no credential used'
    registered_api_model_details = $details
}
$parent = Split-Path -Parent $snapshotPath
New-Item -ItemType Directory -Force -Path $parent | Out-Null
$snapshot | ConvertTo-Json -Depth 30 | Set-Content -LiteralPath $snapshotPath -Encoding utf8
Write-Output ("Saved catalog detail for {0} models to {1}" -f $apiIds.Count, $snapshotPath)
