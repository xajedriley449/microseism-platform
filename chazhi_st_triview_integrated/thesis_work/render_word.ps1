$ErrorActionPreference = 'Stop'
$docPath = (Get-ChildItem -LiteralPath 'E:/bye/code/lunwen/6306论文修订' -Filter '*_逐震参考场融合稿.docx' | Select-Object -First 1).FullName
if ($null -eq $docPath) {
    throw 'Revised thesis is missing.'
}
$pdfPath = [IO.Path]::ChangeExtension($docPath, 'pdf')
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
$word.ScreenUpdating = $false
$doc = $null
try {
    $doc = $word.Documents.Open($docPath)
    $doc.Repaginate()
    for ($i = 0; $i -lt 2; $i++) {
        $fieldResult = $doc.Fields.Update()
        if ($fieldResult -ne 0) {
            throw "Word reports a broken field at index $fieldResult."
        }
        $doc.Repaginate()
    }
    $doc.Save()
    $doc.ExportAsFixedFormat($pdfPath, 17)
    [PSCustomObject]@{
        Docx = $docPath
        Pdf = $pdfPath
        Pages = $doc.ComputeStatistics(2)
        Fields = $doc.Fields.Count
    } | Format-List
} finally {
    if ($null -ne $doc) {
        $doc.Close([ref]0)
        [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($doc)
    }
    try {
        $word.Quit([ref]0)
    } catch {
        # The automation instance can already stop when it closes the last document.
        if ($_.Exception.HResult -ne -2147023174) {
            throw
        }
    }
    [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($word)
}
