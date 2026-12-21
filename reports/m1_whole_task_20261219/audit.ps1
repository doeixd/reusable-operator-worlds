# Exploratory, M1 development only. Run in PowerShell 7 from the checkout root.
param([switch]$Snapshot)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
function Assert-Record($condition, $message) {
    if (!$condition) { throw $message }
}
function Read-JsonRecord($file) {
    Get-Content -LiteralPath $file -Raw | ConvertFrom-Json -AsHashtable
}
function Get-SortCode($word) {
    # Preserve Python numeric tuple order, including slots 10 and 11.
    $a = $word.Split(',')
    144*[int]$a[0] + 12*[int]$a[1] + [int]$a[2]
}
function Test-Blocks($route, $menu) {
    foreach ($i in 0,3,6) {
        if (($route[$i..($i+2)] -join ',') -notin $menu) { return $false }
    }
    return $true
}
function Get-MedianValue($values) {
    $a = @($values | Sort-Object)
    Assert-Record ($a.Count -eq 24) 'expected 24 queries'
    ($a[11]+$a[12])/2
}
function Get-Bounds($nBad,$nTarget,$nWhole,$maxMapped,$nAlt) {
    # At most maxMapped target-containing tasks can be unchanged.
    $other = $nBad - ($nTarget - $maxMapped)
    # Every alt hit costs a distinct mismatch. At most nTarget-nWhole+other
    # such hits can be outside the standalone targets.
    $wholeAlt = $nAlt - ($nTarget - $nWhole) - $other
    [ordered]@{other_changes_max=$other; whole_alternate_min=$wholeAlt
               changed_without_alternate_max=$nBad-$nAlt}
}
$trial = 1,2,3,1,2,3,4,5,6
Assert-Record (Test-Blocks $trial @('1,2,3','4,5,6')) 'positive membership'
Assert-Record (!(Test-Blocks $trial @('1,2,3'))) 'absent block'
Assert-Record ((Get-SortCode '10,4,4') -gt (Get-SortCode '8,9,9')) 'tuple sort'
Assert-Record ((Get-Bounds 34 29 9 3 29).whole_alternate_min -lt 3) 'weaker data must lose guarantee'
$reportHash = @('33D85F0CC0F66D84547AF86A4215F74333EC28F571609C58B8F346F932FA808B',
                '0633827D9EF62F6279A6BCBA91D46605E72CCB99AB18B25A6BFAF0EAB11A4862')
$programHash = @('DF215A25ED21F16B223CD4F679116CDFB2AD170D2FAFFD524286450B32236CE5',
                 '4AE7768BC6FE82015DA67DFCE67F65669E246CA84A6D2F5D0D9C7EC92D1109B9')
$commit = '470a8e89936ea3c83931e4ec47930a9ee31cba30'
$result = [ordered]@{study='M1 exploratory retrospective'; code=$commit; streams=@()}
foreach ($s in 0,1) {
    $key = "w83_s$s"
    $report = "reports/m1_sizing/$key.json"
    $base = if ($Snapshot) { "$PSScriptRoot/inputs/$key" } else { "artifacts/m1_sizing/$key/lifetime" }
    $source = "$base/world_programs.json"
    Assert-Record ((Get-FileHash $report).Hash -eq $reportHash[$s]) 'report changed'
    Assert-Record ((Get-FileHash $source).Hash -eq $programHash[$s]) 'programs changed'
    $doc = Read-JsonRecord $report
    $fp = Read-JsonRecord "$base/fingerprint.json"
    $summary = Read-JsonRecord "$base/summary.json"
    $programs = Read-JsonRecord $source
    $wake = Read-JsonRecord "$base/hard_routes.json"
    $cfg = Get-Content "$base/config.yaml" -Raw
    Assert-Record ($cfg -match '(?m)^  examples_per_task: 128\s*$' -and $cfg -match '(?m)^  evaluation_examples: 256\s*$') 'sizes'
    Assert-Record ($fp.git_commit -eq $commit -and $fp.world_seed -eq 83 -and $fp.operator_slots -eq 12 -and $doc.world -eq 83 -and $doc.stream -eq $s -and $doc.scale -eq 1) 'identity'
    $d = $doc.deep_test
    Assert-Record ($d.slots_distinct -eq 6 -and $d.deep.Count -eq 24 -and $d.top_grams.Count -eq 20) 'diagnostic fields'
    $logs = @(Get-Content "reports/m1_sizing/logs/$key.out.txt" | Where-Object {$_ -match '^deep '})
    Assert-Record ($logs.Count -eq 24 -and (Get-Item "reports/m1_sizing/logs/$key.err.txt").Length -eq 0) 'logs'
    $tasks = @{}
    $raw = @{}
    foreach ($p in $programs) {
        $tasks.Add($p.task_id, ($p.primitive_ids -join ''))
        $r = $wake[$p.task_id]
        Assert-Record ($p.primitive_ids.Count -eq $r.Count -and $r.Count -in 1..5) 'task length'
        if ($r.Count -eq 3) { $raw[($r -join ',')]++ }
    }
    $panel = ($tasks.Keys | Sort-Object | ForEach-Object {"$_=$($tasks[$_])"}) -join '/'
    $deep = @($d.deep | ForEach-Object {$_.program -join ''})
    if ($s -eq 0) { $first = $panel; $test = $deep -join '/' }
    Assert-Record ($panel -ceq $first -and ($deep -join '/') -ceq $test) 'different instances'
    Assert-Record ($tasks.Count -eq 316 -and $wake.Count -eq 317 -and $wake['task_novel_composition_0'].Count -eq 5 -and !$tasks.ContainsKey('task_novel_composition_0') -and $summary.tasks -eq 316 -and $summary.novel_composition.teacher_route.Count -eq 5) 'exposure'
    $short = @($tasks.Values | Where-Object Length -ge 3)
    $single = @($short | Where-Object Length -eq 3)
    $motifs = @($doc.motifs | ForEach-Object {$_ -join ''} | Sort-Object -Unique)
    Assert-Record ($short.Count -eq 192 -and $motifs.Count -eq 6 -and (($single | Sort-Object -Unique) -join '/') -eq ($motifs -join '/')) 'standalone set'
    $freq = [ordered]@{}
    $images = @{}
    foreach ($m in $motifs) {
        $freq[$m] = @($single | Where-Object {$_ -eq $m}).Count
        $images[$m] = ($m.ToCharArray() | ForEach-Object {$d.slot_of[[string]$_]}) -join ','
    }
    $bound = $null
    $lower = [ordered]@{}
    $bad = 192-$d.shallow_routes_equal_mapped
    if ($s -eq 0) {
        Assert-Record ($bad -eq 0) 'cannot reconstruct stream 0'
        foreach ($m in $motifs) { $lower[$images[$m]] = $freq[$m] }
    } else {
        $alt = '10,4,4'
        $old = $images['332']
        Assert-Record ($old -eq '11,11,3' -and !$d.top_grams.Contains($old)) 'omitted anchor image'
        Assert-Record (@($d.slot_of.Values | Where-Object {$_ -in 10,4}).Count -eq 0) 'alternate could be mapped'
        # 10,4,4 cannot overlap itself at shifts 1 or 2 in any length <=5 route.
        $maxOld = ($d.top_grams.Values | Measure-Object -Minimum).Minimum
        $hits = @($short | Where-Object {$_.Contains('332')}).Count
        $bound = Get-Bounds $bad $hits $freq['332'] $maxOld $d.top_grams[$alt]
        $bound.target_tasks = $hits
        $bound.omitted_count_max = $maxOld
        $bound.alternate_occurrences = $d.top_grams[$alt]
        foreach ($m in $motifs) {
            if ($m -ne '332') { $lower[$images[$m]] = $freq[$m]-$bound.other_changes_max }
        }
        $lower[$alt] = $bound.whole_alternate_min
        # Any other extra is a changed standalone without the alternate.
        Assert-Record ($bound.changed_without_alternate_max -lt 3 -and $maxOld -le 3) 'possible competitor'
        foreach ($g in $lower.Keys) {
            Assert-Record ((Get-SortCode $g) -lt (Get-SortCode $old)) 'tie at last rank'
        }
    }
    Assert-Record ($lower.Count -eq 6 -and ($lower.Values | Measure-Object -Minimum).Minimum -ge 3) 'unsupported whole task'
    $menu = @($d.alphabet | ForEach-Object {$_ -join ','})
    Assert-Record ($menu.Count -eq 12 -and (($menu[0..5] | Sort-Object) -join '/') -eq ($lower.Keys | Sort-Object) -join '/') 'prefix set'
    $rawMenu = @($raw.Keys | Where-Object {$raw[$_] -ge 3} | Sort-Object @{Expression={-$raw[$_]}},{Get-SortCode $_} | Select-Object -First 6)
    $rows = foreach ($i in 0..23) {
        $row = $d.deep[$i]
        $a = $row.MINED
        $b = $row.MAPPED
        $route = $a.enum_route
        $program = $deep[$i]
        Assert-Record ($program.Length -eq 9 -and $route.Count -eq 9 -and $a.enum_evaluations -eq 1728) 'depth'
        $distance = @(0..8 | Where-Object {$route[$_] -ne $b.route[$_]}).Count
        foreach ($j in 0,3,6) {
            $block = $program.Substring($j,3)
            Assert-Record ($block -in $motifs -and ($b.route[$j..($j+2)] -join ',') -eq $images[$block]) 'reference alignment'
            $expected = if ($s -eq 1 -and $block -eq '332') { $alt } else { $images[$block] }
            Assert-Record (($route[$j..($j+2)] -join ',') -eq $expected) 'unexpected block'
        }
        Assert-Record ($a.polish_evaluations -eq (9*11+36*143)) 'polish count'
        Assert-Record (($route -join ',') -eq ($a.route -join ',') -and $a.enum_support_mse -eq $a.support_mse) 'polish changed winner'
        Assert-Record ((($a.route -join ',') -eq ($b.route -join ',')) -eq $a.equals_mapped) 'route equality flag'
        Assert-Record ($logs[$i].StartsWith("deep $($i+1): ")) 'log index'
        foreach ($arm in 'MAPPED','MINED','RANDOM','INCUMBENT') {
            $q = $row[$arm].query_nmse
            Assert-Record ($null -ne $q -and [double]::IsFinite($q) -and $q -ge 0 -and $logs[$i].Contains("$arm "+$q.ToString('F4',[cultureinfo]::InvariantCulture))) 'query log'
        }
        [ordered]@{index=$i+1; program=$program; enum_route=$route; differing_slots=$distance; mined=$a.query_nmse; mapped=$b.query_nmse
            delta=$a.query_nmse-$b.query_nmse; same_route=$a.equals_mapped; support_delta=$a.support_mse-$b.support_mse
            in_whole_six=Test-Blocks $route $lower.Keys; in_wake_six=Test-Blocks $route $rawMenu
            in_first_five=Test-Blocks $route $menu[0..4]}
    }
    $stats = [ordered]@{}
    foreach ($arm in 'MAPPED','MINED','RANDOM','INCUMBENT') {
        $q = @($d.deep | ForEach-Object {$_[$arm].query_nmse})
        $stats[$arm] = [ordered]@{below_point20=@($q | Where-Object {$_ -lt 0.20}).Count; median=Get-MedianValue $q}
        if ($arm -ne 'MAPPED') { $stats[$arm].search_seconds = ($d.deep | ForEach-Object {$_[$arm].seconds} | Measure-Object -Sum).Sum }
    }
    $hashes = [ordered]@{}
    foreach ($file in @($report,"reports/m1_sizing/logs/$key.out.txt",$source,"$base/summary.json","$base/hard_routes.json","$base/fingerprint.json","$base/config.yaml")) {
        $hashes[(Split-Path -Leaf $file)]=(Get-FileHash $file).Hash
    }
    $result.streams += [ordered]@{key=$key; sha256=$hashes; distinct_programs=($deep | Sort-Object -Unique).Count
        standalone=$freq; mapping_mismatches=$bad; bounds=$bound; min_whole_counts=$lower; raw_wake_menu=$rawMenu
        wake_prequential_nats=$summary.cumulative_prequential_gaussian_log_loss; formation_seconds=$doc.formation_seconds
        metrics=$stats; polish_evaluations=($d.deep.MINED.polish_evaluations | Measure-Object -Sum).Sum
        better=@($rows | Where-Object {$_.delta -lt 0}).Count; worse=@($rows | Where-Object {$_.delta -gt 0}).Count
        equal=@($rows | Where-Object {$_.delta -eq 0}).Count; whole_hits=@($rows | Where-Object in_whole_six).Count
        raw_hits=@($rows | Where-Object in_wake_six).Count; first_five_hits=@($rows | Where-Object in_first_five).Count; rows=$rows}
}
$result | ConvertTo-Json -Depth 10
