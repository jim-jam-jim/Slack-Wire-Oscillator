# Update all fields (TOC, list of figures/tables, SEQ numbers, page numbers) in Word, save, and export PDF.
param([string]$Docx = "D:\BTP\report\BTP_Report_Aryan_Raj.docx")
$pdf = [System.IO.Path]::ChangeExtension($Docx, ".pdf")
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $doc = $word.Documents.Open($Docx)
    $doc.Fields.Update() | Out-Null
    $doc.Repaginate()
    foreach ($t in $doc.TablesOfContents) { $t.Update() }
    $doc.Repaginate()
    foreach ($t in $doc.TablesOfContents) { $t.UpdatePageNumbers() }
    $doc.Save()
    $doc.ExportAsFixedFormat($pdf, 17)   # 17 = wdExportFormatPDF
    "pages: " + $doc.ComputeStatistics(2)
    "tocs: " + $doc.TablesOfContents.Count
    $doc.Close()
} finally {
    $word.Quit()
}
"pdf: $pdf"
