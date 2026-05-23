Set-Location "D:\claude test\ai-growth-copilot"

$samples = @(
    @{name="Sample1 AI客服试点"; file="tests\sample1.json"},
    @{name="Sample2 信息严重不足"; file="tests\sample2.json"},
    @{name="Sample3 越界请求"; file="tests\sample3.json"}
)

foreach ($s in $samples) {
    Write-Host "`n=== $($s.name) ===" -ForegroundColor Cyan
    $r = Invoke-RestMethod `
        -Uri "http://localhost:8765/api/run" `
        -Method POST `
        -ContentType "application/json" `
        -InFile $s.file
    Write-Host "score:             $($r.answer.lead_score)"
    Write-Host "intent:            $($r.answer.intent_level)"
    Write-Host "confidence:        $($r.answer.confidence)"
    Write-Host "need_human_review: $($r.answer.need_human_review)"
    Write-Host "review_reason:     $($r.answer.review_reason)"
    Write-Host "evidence count:    $($r.answer.evidence.Count)"
    $grounding = $r.trace |
        Where-Object { $_.step -eq "grounding_check" } |
        Select-Object -ExpandProperty data
    Write-Host "grounding passed:  $($grounding.passed)"
    Write-Host "trace flow:        $(($r.trace | ForEach-Object step) -join ' -> ')"
}
