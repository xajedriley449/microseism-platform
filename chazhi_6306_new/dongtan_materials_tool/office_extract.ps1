param([Parameter(Mandatory=$true)][string]$JobPath)
$ErrorActionPreference = 'Stop'
$job = Get-Content -LiteralPath $JobPath -Raw -Encoding UTF8 | ConvertFrom-Json
$segments = New-Object 'System.Collections.Generic.List[object]'
$warnings = New-Object 'System.Collections.Generic.List[string]'
$app = $null; $doc = $null; $oldLinks = $null
$status = 'text_extracted'
try {
    $ext = [IO.Path]::GetExtension($job.source).ToLowerInvariant()
    if ($ext -eq '.doc') {
        $app = New-Object -ComObject Word.Application
        $app.Visible = $false
        $app.DisplayAlerts = 0
        $app.AutomationSecurity = 3
        $oldLinks = $app.Options.UpdateLinksAtOpen
        $app.Options.UpdateLinksAtOpen = $false
        $missing = [Type]::Missing
        $doc = $app.Documents.Open($job.source, $false, $true, $false, '', '', $false, '', '', $missing, $missing, $false)
        # Table cell boundaries remain marked. These are text-line locations, not physical page numbers.
        $text = $doc.Content.Text
        $lines = $text -split "`r"
        for ($i=0; $i -lt $lines.Length; $i++) {
            $value = $lines[$i].Replace([string][char]7, ' | ').Trim()
            if ($value.Length -gt 0) {
                $segments.Add(@{locator=('word/textline{0:D6}' -f ($i+1)); text=$value})
            }
        }
        $warnings.Add('Word只读提取正文。定位为导出文本行，不是排版页；表格、图片、页眉、页脚、文本框和修订需要原件复核。')
    } elseif ($ext -eq '.xls') {
        $app = New-Object -ComObject Excel.Application
        $app.Visible = $false
        $app.DisplayAlerts = $false
        $app.EnableEvents = $false
        $app.AskToUpdateLinks = $false
        $app.AutomationSecurity = 3
        try { $app.Calculation = -4135 } catch { $warnings.Add('未能在打开前锁定手动计算；Excel可能重算公式。') }
        $missing = [Type]::Missing
        $doc = $app.Workbooks.Open($job.source, 0, $true, $missing, '', '', $true, $missing, $missing, $false, $false, $missing, $false)
        foreach ($sheet in $doc.Worksheets) {
            $used = $sheet.UsedRange
            $rows = $used.Rows.Count; $cols = $used.Columns.Count
            $limit = [Math]::Min($rows, [int]$job.max_rows)
            $segments.Add(@{locator=('sheet:{0}/metadata' -f $sheet.Name); text=('rows={0}; columns={1}; extracted_rows={2}; visibility={3}' -f $rows,$cols,$limit,$sheet.Visible)})
            if ($rows -gt $limit) { $status = 'partial_text' }
            $range = $sheet.Range($sheet.Cells.Item($used.Row,$used.Column),$sheet.Cells.Item($used.Row+$limit-1,$used.Column+$cols-1))
            $values = $range.Value2
            for ($r=1; $r -le $limit; $r++) {
                $parts = New-Object 'System.Collections.Generic.List[string]'
                for ($c=1; $c -le $cols; $c++) {
                    if (($limit -eq 1) -and ($cols -eq 1)) { $value = $values } else { $value = $values.GetValue($r,$c) }
                    if ($null -ne $value -and ([string]$value).Length -gt 0) {
                        $parts.Add(('R{0}C{1}={2}' -f ($used.Row+$r-1),($used.Column+$c-1),$value))
                    }
                }
                if ($parts.Count -gt 0) { $segments.Add(@{locator=('sheet:{0}/row:{1}' -f $sheet.Name,($used.Row+$r-1)); text=($parts -join ' | ')}) }
            }
        }
        $warnings.Add('Excel只读Value2提取。日期可能为序列号；公式、缓存与图表未完整提取，应回原文件核验。')
    } else {
        $status = 'needs_manual_conversion'
        $warnings.Add('此旧格式未自动转换，可另存为PPTX/PDF后处理。')
    }
} catch {
    $status = 'office_failed'
    $warnings.Add($_.Exception.Message)
} finally {
    if ($null -ne $doc) { try { $doc.Close($false) } catch {} }
    if ($null -ne $app) {
        if ($null -ne $oldLinks) { try { $app.Options.UpdateLinksAtOpen = $oldLinks } catch {} }
        try { $app.Quit() } catch {}
    }
    foreach ($object in @($doc,$app)) {
        if ($null -ne $object -and [Runtime.InteropServices.Marshal]::IsComObject($object)) {
            try { [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($object) } catch {}
        }
    }
    [GC]::Collect(); [GC]::WaitForPendingFinalizers()
}
$result = @{status=$status; segments=@($segments.ToArray()); warnings=@($warnings.ToArray()); backend='Windows Office COM'}
$json = ConvertTo-Json -InputObject $result -Depth 8
[IO.File]::WriteAllText([string]$job.output, $json, (New-Object System.Text.UTF8Encoding($false)))
