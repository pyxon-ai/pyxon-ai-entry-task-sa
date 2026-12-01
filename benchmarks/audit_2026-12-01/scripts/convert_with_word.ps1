param([string]$Dir)
# Save each DOCX as a genuine Word 97-2003 .doc (wdFormatDocument = 0) and as PDF (wdFormatPDF = 17).
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    Get-ChildItem -Path $Dir -Filter *.docx | ForEach-Object {
        $doc = $word.Documents.Open($_.FullName, $false, $true)
        $base = Join-Path $Dir $_.BaseName
        $doc.SaveAs2([ref]($base + ".doc"), [ref]0)
        $doc.SaveAs2([ref]($base + ".pdf"), [ref]17)
        $doc.Close([ref]0)
        "converted " + $_.Name
    }
} finally {
    $word.Quit()
}
