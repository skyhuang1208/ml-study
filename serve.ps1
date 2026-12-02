param(
    [int]$Port = 8765,
    [string]$HostAddr = "127.0.0.1"
)

$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$QaDir = Join-Path $RootDir "qa-logs"
$ConvJsonPath = Join-Path $QaDir "conversations.json"
$QaIndexPath = Join-Path $QaDir "qa-index.md"
$EnvPath = Join-Path $RootDir ".env"

if (-not (Test-Path $QaDir)) {
    New-Item -ItemType Directory -Path $QaDir -Force | Out-Null
}
if (-not (Test-Path $ConvJsonPath)) {
    [System.IO.File]::WriteAllText($ConvJsonPath, "[]", [System.Text.Encoding]::UTF8)
}
if (-not (Test-Path $QaIndexPath)) {
    [System.IO.File]::WriteAllText($QaIndexPath, "# Saved Follow-Up Q&A Index`r`n`r`nNo follow-up conversations logged yet.`r`n", [System.Text.Encoding]::UTF8)
}

function Load-DotEnv {
    param([string]$Path)
    $map = @{}
    if (Test-Path $Path) {
        $lines = [System.IO.File]::ReadAllLines($Path, [System.Text.Encoding]::UTF8)
        foreach ($rawLine in $lines) {
            $line = $rawLine.Trim()
            if ([string]::IsNullOrWhiteSpace($line) -or $line.StartsWith("#")) { continue }
            $eqIdx = $line.IndexOf("=")
            if ($eqIdx -gt 0) {
                $k = $line.Substring(0, $eqIdx).Trim()
                $v = $line.Substring($eqIdx + 1).Trim()
                if (($v.StartsWith('"') -and $v.EndsWith('"')) -or ($v.StartsWith("'") -and $v.EndsWith("'"))) {
                    if ($v.Length -ge 2) { $v = $v.Substring(1, $v.Length - 2) }
                }
                $map[$k] = $v
            }
        }
    }
    return $map
}

function Get-MimeType {
    param([string]$FilePath)
    $ext = [System.IO.Path]::GetExtension($FilePath).ToLowerInvariant()
    switch ($ext) {
        ".html" { return "text/html; charset=utf-8" }
        ".css"  { return "text/css; charset=utf-8" }
        ".js"   { return "application/javascript; charset=utf-8" }
        ".json" { return "application/json; charset=utf-8" }
        ".md"   { return "text/markdown; charset=utf-8" }
        ".svg"  { return "image/svg+xml" }
        ".png"  { return "image/png" }
        ".jpg"  { return "image/jpeg" }
        ".ico"  { return "image/x-icon" }
        default { return "application/octet-stream" }
    }
}

function Serialize-JsonArray {
    param($Items)
    $arr = @($Items)
    if ($arr.Count -eq 0) { return "[]" }
    if ($arr.Count -eq 1) {
        $single = ConvertTo-Json -InputObject $arr[0] -Depth 20
        return "[$single]"
    }
    return (ConvertTo-Json -InputObject $arr -Depth 20)
}

function Read-Conversations {
    if (-not (Test-Path $ConvJsonPath)) { return @() }
    $raw = [System.IO.File]::ReadAllText($ConvJsonPath, [System.Text.Encoding]::UTF8).Trim()
    if ([string]::IsNullOrWhiteSpace($raw)) { return @() }
    $parsed = $raw | ConvertFrom-Json
    if ($null -eq $parsed) { return @() }
    if ($parsed -is [System.Array]) { return @($parsed) }
    return @($parsed)
}

function Write-ConversationsAndIndex {
    param($Conversations)
    $arr = @($Conversations)
    $jsonOut = Serialize-JsonArray -Items $arr
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($ConvJsonPath, $jsonOut, $utf8NoBom)

    $sb = New-Object System.Text.StringBuilder
    [void]$sb.AppendLine("# Saved Follow-Up Q&A Index")
    [void]$sb.AppendLine("")
    [void]$sb.AppendLine("This file is automatically maintained by ``serve.ps1`` whenever follow-up Q&A threads are saved or updated.")
    [void]$sb.AppendLine("When asking your coding agent to update the website curriculum, ask it to inspect ``[UNMERGED]`` entries here and in ``conversations.json``.")
    [void]$sb.AppendLine("")

    if ($arr.Count -eq 0) {
        [void]$sb.AppendLine("_No follow-up conversations logged yet._")
    } else {
        $sorted = $arr | Sort-Object -Property updatedAt -Descending
        foreach ($conv in $sorted) {
            $statusTag = if ($conv.mergedIntoSite -eq $true) { "[MERGED]" } else { "[UNMERGED]" }
            $flagTag = if ($conv.flagForUpdate -eq $true) { " [FLAGGED FOR UPDATE]" } else { "" }
            $secLabel = if ([string]::IsNullOrWhiteSpace($conv.sectionTitle)) { "General ML" } else { $conv.sectionTitle }
            if ($conv.kind -eq "feedback") {
                $actUpper = if ([string]::IsNullOrWhiteSpace($conv.actionType)) { "REVISE" } else { $conv.actionType.ToUpperInvariant() }
                [void]$sb.AppendLine("## $statusTag [FEEDBACK · $actUpper] $secLabel")
                [void]$sb.AppendLine("- **Feedback ID**: ``$($conv.id)``")
                if (-not [string]::IsNullOrWhiteSpace($conv.sectionId)) {
                    [void]$sb.AppendLine("- **Section ID**: ``$($conv.sectionId)``")
                }
                [void]$sb.AppendLine("- **Action**: ``$($conv.actionType)``")
                [void]$sb.AppendLine("- **Updated**: $($conv.updatedAt)")
                if (-not [string]::IsNullOrWhiteSpace($conv.highlightedQuote)) {
                    [void]$sb.AppendLine("- **Highlighted Passage**: > $($conv.highlightedQuote)")
                }
                [void]$sb.AppendLine("")
                $fbBody = if (-not [string]::IsNullOrWhiteSpace($conv.feedbackText)) { $conv.feedbackText } elseif ($null -ne $conv.messages -and @($conv.messages).Count -gt 0) { $conv.messages[0].text } else { "" }
                [void]$sb.AppendLine($fbBody)
                [void]$sb.AppendLine("")
                [void]$sb.AppendLine("---")
                [void]$sb.AppendLine("")
                continue
            }
            [void]$sb.AppendLine("## $statusTag$flagTag $secLabel")
            [void]$sb.AppendLine("- **Thread ID**: ``$($conv.id)``")
            [void]$sb.AppendLine("- **Updated**: $($conv.updatedAt)")
            if (-not [string]::IsNullOrWhiteSpace($conv.model)) {
                [void]$sb.AppendLine("- **Model**: ``$($conv.model)``")
            }
            if (-not [string]::IsNullOrWhiteSpace($conv.highlightedQuote)) {
                [void]$sb.AppendLine("- **Highlighted Passage**: > $($conv.highlightedQuote)")
            }
            [void]$sb.AppendLine("")
            foreach ($msg in @($conv.messages)) {
                $roleLabel = if ($msg.role -eq "user") { "**User**" } else { "**Assistant**" }
                [void]$sb.AppendLine("### $roleLabel")
                [void]$sb.AppendLine($msg.text)
                [void]$sb.AppendLine("")
                if ($null -ne $msg.citations -and @($msg.citations).Count -gt 0) {
                    [void]$sb.AppendLine("**Sources:**")
                    foreach ($c in @($msg.citations)) {
                        [void]$sb.AppendLine("- [$($c.title)]($($c.uri))")
                    }
                    [void]$sb.AppendLine("")
                }
            }
            [void]$sb.AppendLine("---")
            [void]$sb.AppendLine("")
        }
    }
    [System.IO.File]::WriteAllText($QaIndexPath, $sb.ToString(), $utf8NoBom)
}

function Send-HttpResponse {
    param(
        [System.Net.Sockets.NetworkStream]$Stream,
        [int]$StatusCode,
        [string]$StatusText,
        [string]$ContentType,
        [byte[]]$BodyBytes
    )
    $headerSb = New-Object System.Text.StringBuilder
    [void]$headerSb.Append("HTTP/1.1 $StatusCode $StatusText`r`n")
    [void]$headerSb.Append("Content-Type: $ContentType`r`n")
    [void]$headerSb.Append("Content-Length: $($BodyBytes.Length)`r`n")
    [void]$headerSb.Append("Access-Control-Allow-Origin: *`r`n")
    [void]$headerSb.Append("Access-Control-Allow-Methods: GET, POST, OPTIONS`r`n")
    [void]$headerSb.Append("Access-Control-Allow-Headers: Content-Type, X-Gemini-Api-Key`r`n")
    [void]$headerSb.Append("Cache-Control: no-store`r`n")
    [void]$headerSb.Append("Connection: close`r`n`r`n")
    $headerBytes = [System.Text.Encoding]::ASCII.GetBytes($headerSb.ToString())
    $Stream.Write($headerBytes, 0, $headerBytes.Length)
    if ($BodyBytes.Length -gt 0) {
        $Stream.Write($BodyBytes, 0, $BodyBytes.Length)
    }
    $Stream.Flush()
}

function Send-JsonResponse {
    param(
        [System.Net.Sockets.NetworkStream]$Stream,
        [int]$StatusCode,
        [string]$StatusText,
        [string]$JsonText
    )
    $bytes = [System.Text.Encoding]::UTF8.GetBytes($JsonText)
    Send-HttpResponse -Stream $Stream -StatusCode $StatusCode -StatusText $StatusText -ContentType "application/json; charset=utf-8" -BodyBytes $bytes
}

function Find-HeaderEnd {
    param([byte[]]$Buffer, [int]$Length)
    for ($i = 0; $i -le ($Length - 4); $i++) {
        if ($Buffer[$i] -eq 13 -and $Buffer[$i + 1] -eq 10 -and $Buffer[$i + 2] -eq 13 -and $Buffer[$i + 3] -eq 10) {
            return $i
        }
    }
    return -1
}

function Invoke-GeminiProxy {
    param(
        [string]$BodyJson,
        [hashtable]$Headers
    )
    $reqObj = $BodyJson | ConvertFrom-Json
    $envMap = Load-DotEnv -Path $EnvPath
    $apiKey = $null
    if ($Headers.ContainsKey("x-gemini-api-key") -and -not [string]::IsNullOrWhiteSpace($Headers["x-gemini-api-key"])) {
        $apiKey = $Headers["x-gemini-api-key"].Trim()
    } elseif ($envMap.ContainsKey("GEMINI_API_KEY") -and -not [string]::IsNullOrWhiteSpace($envMap["GEMINI_API_KEY"])) {
        $apiKey = $envMap["GEMINI_API_KEY"].Trim()
    } elseif (-not [string]::IsNullOrWhiteSpace($env:GEMINI_API_KEY)) {
        $apiKey = $env:GEMINI_API_KEY.Trim()
    }

    if ([string]::IsNullOrWhiteSpace($apiKey)) {
        return @{
            StatusCode = 400
            StatusText = "Bad Request"
            Json = '{"error":{"message":"No Gemini API key configured. Add GEMINI_API_KEY to .env or enter it in Settings."}}'
        }
    }

    $model = if ([string]::IsNullOrWhiteSpace($reqObj.model)) { "gemini-3.5-flash-lite" } else { $reqObj.model.Trim() }
    $payload = @{
        model = $model
        input = [string]$reqObj.input
    }
    if (-not [string]::IsNullOrWhiteSpace($reqObj.system_instruction)) {
        $payload["system_instruction"] = [string]$reqObj.system_instruction
    }
    if (-not [string]::IsNullOrWhiteSpace($reqObj.previous_interaction_id)) {
        $payload["previous_interaction_id"] = [string]$reqObj.previous_interaction_id
    }
    if ($reqObj.useWebSearch -eq $true) {
        $toolsList = New-Object System.Collections.ArrayList
        [void]$toolsList.Add(@{ type = "google_search" })
        $payload["tools"] = $toolsList
    }

    $payloadJson = ConvertTo-Json -InputObject $payload -Depth 20
    $payloadBytes = [System.Text.Encoding]::UTF8.GetBytes($payloadJson)

    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    $endpoint = "https://generativelanguage.googleapis.com/v1beta/interactions"
    $httpReq = [System.Net.HttpWebRequest]::Create($endpoint)
    $httpReq.Method = "POST"
    $httpReq.ContentType = "application/json; charset=utf-8"
    $httpReq.Headers.Add("x-goog-api-key", $apiKey)
    $httpReq.Timeout = 120000
    $httpReq.ContentLength = $payloadBytes.Length

    $reqStream = $httpReq.GetRequestStream()
    $reqStream.Write($payloadBytes, 0, $payloadBytes.Length)
    $reqStream.Close()

    try {
        $resp = $httpReq.GetResponse()
        $reader = New-Object System.IO.StreamReader($resp.GetResponseStream(), [System.Text.Encoding]::UTF8)
        $respBody = $reader.ReadToEnd()
        $reader.Close()
        $resp.Close()
        return @{ StatusCode = 200; StatusText = "OK"; Json = $respBody }
    } catch [System.Net.WebException] {
        $webEx = $_.Exception
        $statusCode = 502
        $errBody = $null
        if ($null -ne $webEx.Response) {
            $httpResp = [System.Net.HttpWebResponse]$webEx.Response
            $statusCode = [int]$httpResp.StatusCode
            $errReader = New-Object System.IO.StreamReader($httpResp.GetResponseStream(), [System.Text.Encoding]::UTF8)
            $errBody = $errReader.ReadToEnd()
            $errReader.Close()
            $httpResp.Close()
        }
        if ([string]::IsNullOrWhiteSpace($errBody)) {
            $msg = ($webEx.Message -replace '"', '\"')
            $errBody = "{`"error`":{`"message`":`"$msg`"}}"
        }
        return @{ StatusCode = $statusCode; StatusText = "Upstream Error"; Json = $errBody }
    }
}

$ip = [System.Net.IPAddress]::Parse($HostAddr)
$listener = New-Object System.Net.Sockets.TcpListener($ip, $Port)
$listener.Start()

Write-Host "=================================================="
Write-Host " ML Mastery Local Server running at:"
Write-Host "   http://${HostAddr}:${Port}/"
Write-Host " Q&A logs directory: $QaDir"
Write-Host " Press Ctrl+C to stop."
Write-Host "=================================================="

try {
    while ($true) {
        $client = $listener.AcceptTcpClient()
        try {
            $client.ReceiveTimeout = 15000
            $stream = $client.GetStream()
            $mem = New-Object System.IO.MemoryStream
            $chunk = New-Object byte[] 8192
            $headerEnd = -1
            $totalHeaderLen = 0
            $contentLength = 0

            while ($true) {
                $bytesRead = $stream.Read($chunk, 0, $chunk.Length)
                if ($bytesRead -le 0) { break }
                $mem.Write($chunk, 0, $bytesRead)
                $buf = $mem.GetBuffer()
                $len = [int]$mem.Length

                if ($headerEnd -lt 0) {
                    $headerEnd = Find-HeaderEnd -Buffer $buf -Length $len
                    if ($headerEnd -ge 0) {
                        $totalHeaderLen = $headerEnd + 4
                        $headerStr = [System.Text.Encoding]::UTF8.GetString($buf, 0, $headerEnd)
                        foreach ($hline in ($headerStr -split "`r`n")) {
                            if ($hline -match "^Content-Length:\s*(\d+)") {
                                $contentLength = [int]$Matches[1]
                            }
                        }
                    }
                }
                if ($headerEnd -ge 0 -and $len -ge ($totalHeaderLen + $contentLength)) {
                    break
                }
            }

            if ($headerEnd -lt 0) {
                $client.Close()
                continue
            }

            $allBytes = $mem.ToArray()
            $headerText = [System.Text.Encoding]::UTF8.GetString($allBytes, 0, $headerEnd)
            $headerLines = $headerText -split "`r`n"
            $requestLine = $headerLines[0].Split(" ")
            $method = $requestLine[0].ToUpperInvariant()
            $rawTarget = if ($requestLine.Length -ge 2) { $requestLine[1] } else { "/" }
            $pathOnly = ($rawTarget -split "\?")[0]

            $headers = @{}
            for ($i = 1; $i -lt $headerLines.Length; $i++) {
                $colon = $headerLines[$i].IndexOf(":")
                if ($colon -gt 0) {
                    $hk = $headerLines[$i].Substring(0, $colon).Trim().ToLowerInvariant()
                    $hv = $headerLines[$i].Substring($colon + 1).Trim()
                    $headers[$hk] = $hv
                }
            }

            $bodyText = ""
            if ($contentLength -gt 0 -and $allBytes.Length -ge ($totalHeaderLen + $contentLength)) {
                $bodyText = [System.Text.Encoding]::UTF8.GetString($allBytes, $totalHeaderLen, $contentLength)
            }

            if ($method -eq "OPTIONS") {
                Send-HttpResponse -Stream $stream -StatusCode 204 -StatusText "No Content" -ContentType "text/plain" -BodyBytes ([byte[]]@())
            }
            elseif ($method -eq "GET" -and $pathOnly -eq "/api/health") {
                $envMap = Load-DotEnv -Path $EnvPath
                $hasKey = ($envMap.ContainsKey("GEMINI_API_KEY") -and -not [string]::IsNullOrWhiteSpace($envMap["GEMINI_API_KEY"])) -or (-not [string]::IsNullOrWhiteSpace($env:GEMINI_API_KEY))
                $healthObj = @{
                    ok = $true
                    mode = "local-server"
                    hasEnvKey = $hasKey
                    qaLogsPath = "qa-logs"
                }
                Send-JsonResponse -Stream $stream -StatusCode 200 -StatusText "OK" -JsonText (ConvertTo-Json -InputObject $healthObj -Compress)
            }
            elseif ($method -eq "GET" -and $pathOnly -eq "/api/conversations") {
                $convs = Read-Conversations
                Send-JsonResponse -Stream $stream -StatusCode 200 -StatusText "OK" -JsonText (Serialize-JsonArray -Items $convs)
            }
            elseif ($method -eq "POST" -and $pathOnly -eq "/api/conversations") {
                $payload = $bodyText | ConvertFrom-Json
                $existing = New-Object System.Collections.ArrayList
                foreach ($item in (Read-Conversations)) { [void]$existing.Add($item) }

                if ($payload.action -eq "delete" -and -not [string]::IsNullOrWhiteSpace($payload.id)) {
                    $kept = New-Object System.Collections.ArrayList
                    foreach ($item in $existing) {
                        if ($item.id -ne $payload.id) { [void]$kept.Add($item) }
                    }
                    Write-ConversationsAndIndex -Conversations $kept.ToArray()
                    Send-JsonResponse -Stream $stream -StatusCode 200 -StatusText "OK" -JsonText '{"ok":true,"deleted":true}'
                } else {
                    $updatedList = New-Object System.Collections.ArrayList
                    $replaced = $false
                    foreach ($item in $existing) {
                        if ($item.id -eq $payload.id) {
                            [void]$updatedList.Add($payload)
                            $replaced = $true
                        } else {
                            [void]$updatedList.Add($item)
                        }
                    }
                    if (-not $replaced) {
                        [void]$updatedList.Add($payload)
                    }
                    Write-ConversationsAndIndex -Conversations $updatedList.ToArray()
                    Send-JsonResponse -Stream $stream -StatusCode 200 -StatusText "OK" -JsonText '{"ok":true,"saved":true}'
                }
            }
            elseif ($method -eq "POST" -and $pathOnly -eq "/api/ask") {
                $res = Invoke-GeminiProxy -BodyJson $bodyText -Headers $headers
                Send-JsonResponse -Stream $stream -StatusCode $res.StatusCode -StatusText $res.StatusText -JsonText $res.Json
            }
            elseif ($method -eq "GET") {
                $rel = [System.Uri]::UnescapeDataString($pathOnly.TrimStart("/"))
                if ([string]::IsNullOrWhiteSpace($rel)) { $rel = "index.html" }
                $rel = $rel -replace "/", "\"
                if ($rel.Contains("..")) {
                    $errBytes = [System.Text.Encoding]::UTF8.GetBytes("Forbidden")
                    Send-HttpResponse -Stream $stream -StatusCode 403 -StatusText "Forbidden" -ContentType "text/plain" -BodyBytes $errBytes
                } else {
                    $targetPath = [System.IO.Path]::GetFullPath((Join-Path $RootDir $rel))
                    $rootFull = [System.IO.Path]::GetFullPath($RootDir)
                    if (-not $targetPath.StartsWith($rootFull, [System.StringComparison]::OrdinalIgnoreCase)) {
                        $errBytes = [System.Text.Encoding]::UTF8.GetBytes("Forbidden")
                        Send-HttpResponse -Stream $stream -StatusCode 403 -StatusText "Forbidden" -ContentType "text/plain" -BodyBytes $errBytes
                    } elseif (Test-Path $targetPath -PathType Leaf) {
                        $fileBytes = [System.IO.File]::ReadAllBytes($targetPath)
                        $mime = Get-MimeType -FilePath $targetPath
                        Send-HttpResponse -Stream $stream -StatusCode 200 -StatusText "OK" -ContentType $mime -BodyBytes $fileBytes
                    } else {
                        $nfBytes = [System.Text.Encoding]::UTF8.GetBytes("Not Found")
                        Send-HttpResponse -Stream $stream -StatusCode 404 -StatusText "Not Found" -ContentType "text/plain" -BodyBytes $nfBytes
                    }
                }
            }
            else {
                $naBytes = [System.Text.Encoding]::UTF8.GetBytes("Method Not Allowed")
                Send-HttpResponse -Stream $stream -StatusCode 405 -StatusText "Method Not Allowed" -ContentType "text/plain" -BodyBytes $naBytes
            }
        } catch {
            Write-Warning ("Request error: " + $_.Exception.Message)
        } finally {
            $client.Close()
        }
    }
} finally {
    $listener.Stop()
}
