# Exploratory supply check only. Teacher programs are exclusively for panel design.
param([switch]$Snapshot)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
function Read-PanelData($p) { Get-Content -Raw -LiteralPath $p | ConvertFrom-Json -AsHashtable }
function Assert-Panel($test,$why) { if (!$test) { throw $why } }
function Get-Bag($w) {
    $c=$w.ToCharArray()
    [array]::Sort($c)
    -join $c
}
function Get-Pairs($source,$reference) {
    # Equal primitive multisets induce disjoint complete bipartite graphs.
    $pairs=@()
    foreach ($bag in @($reference.Keys | Sort-Object)) {
        if (!$source.ContainsKey($bag)) { continue }
        $a=@($source[$bag] | Sort-Object -Unique)
        $b=@($reference[$bag] | Sort-Object -Unique)
        for ($i=0; $i -lt [math]::Min($a.Count,$b.Count); $i++) {
            $pairs+="$($a[$i])/$($b[$i])"
        }
    }
    return $pairs
}
function Get-PanelSupply($words,$probe,$w) {
    $short=@($words | Where-Object Length -le 5)
    $whole=@($words | Where-Object Length -eq 3 | Sort-Object -Unique)
    $exclude=@($words | Where-Object Length -eq 9)+@($probe)
    Assert-Panel ($short.Count -eq 316 -and $whole.Count -eq 6 -and $exclude.Count -eq 49 -and $probe.Length -eq 9) 'lengths'
    $freq=@{}
    foreach ($p in $short) {
        for ($i=0;$i -le $p.Length-3;$i++) { $freq[$p.Substring($i,3)]++ }
    }
    $rank=@($freq.Keys | Sort-Object @{Expression={-$freq[$_]}},{$_})
    Assert-Panel ($freq[$rank[5]] -gt $freq[$rank[6]] -and (($rank[0..5]|Sort-Object) -join '/') -eq ($whole -join '/')) 'top six premise'
    $cut=[math]::Max(3,[int]$freq[$rank[11]])
    $outer=@($rank | Where-Object {$_ -notin $whole -and $freq[$_] -ge $cut})
    $eligible=@($rank | Where-Object {$_ -notin $whole -and $freq[$_] -ge 3})
    $distinct=@($short | Sort-Object -Unique)
    $context=@{}
    $edge=@{}
    foreach ($word in $distinct) {
        if ($word.Length -lt 4) { continue }
        foreach ($g in $eligible) {
            if ($word.Contains($g)) { $context[$g]++ }
            if ($word.StartsWith($g) -or $word.EndsWith($g)) { $edge[$g]++ }
        }
    }
    $diverse=@($eligible | Where-Object {$context[$_] -ge 3})
    $edgeOnly=@($eligible | Where-Object {$edge[$_] -ge 3})
    $interior=@($diverse | Where-Object {!$edge.ContainsKey($_)})
    $ref=@{}
    foreach ($a in $whole) { foreach ($b in $whole) { foreach ($c in $whole) {
        $p=$a+$b+$c
        if ($a -eq $b -or $a -eq $c -or $b -eq $c -or $p -in $exclude) { continue }
        $bag=Get-Bag $p
        if (!$ref.ContainsKey($bag)) { $ref[$bag]=@() }
        $ref[$bag]+=$p
    }}}
    $cut18=[math]::Max(3,[int]$freq[$rank[17]])
    $sure18=@($eligible | Where-Object {$freq[$_] -gt $cut18})
    $maybe18=@($eligible | Where-Object {$freq[$_] -ge $cut18})
    if ($maybe18.Count -le 12) { $sure18=$maybe18 }
    $menus=[ordered]@{all_repeated=$eligible; optimistic_ties=$outer; certain_18=$sure18; optimistic_18=$maybe18
                      distinct_contexts=$diverse; edges_only=$edgeOnly}
    if ($w -eq 83) {
        # Decode the committed M1 stream-0 menu solely for this diagnostic.
        $d=(Read-PanelData 'reports/m1_sizing/w83_s0.json').deep_test
        $inv=@{}
        foreach ($id in $d.slot_of.Keys) { $inv[[int]$d.slot_of[$id]]=$id }
        $menus.s0_actual=@($d.alphabet[6..11] | ForEach-Object { ($inv[[int]$_[0]]+$inv[[int]$_[1]]+$inv[[int]$_[2]]) })
        Assert-Panel ($d.shallow_routes_equal_mapped -eq 192 -and @($menus.s0_actual | Where-Object {$_ -notin $outer}).Count -eq 0) 'M1 decoding'
    }
    $sets=[ordered]@{}
    foreach ($name in $menus.Keys) {
        $alphabet=$menus[$name]
        $base=@{}
        $strict=@{}
        $n=0
        $clean=0
        foreach ($a in $alphabet) { foreach ($b in $alphabet) { foreach ($c in $alphabet) {
            if ($a -eq $b -or $a -eq $c -or $b -eq $c) {continue}
            $p=$a+$b+$c
            if ($p -in $exclude) {continue}
            $n++
            $hit=$false
            foreach ($g in $whole) { if ($p.Contains($g)) { $hit=$true; break } }
            if (!$hit) { $clean++ }
            $bag=Get-Bag $p
            if (!$ref.ContainsKey($bag)) { continue }
            if (!$base.ContainsKey($bag)) { $base[$bag]=@() }
            $base[$bag]+=$p
            if ($hit) {continue}
            if (!$strict.ContainsKey($bag)) { $strict[$bag]=@() }
            $strict[$bag]+=$p
        }}}
        $relaxed=@(Get-Pairs $base $ref)
        $pairs=@(Get-Pairs $strict $ref)
        $sets[$name]=[ordered]@{alphabet=$alphabet; candidates=$n; clean=$clean; aligned_pairs=$relaxed.Count; strict_pairs=$pairs.Count; pairs=$pairs}
    }
    [ordered]@{world=$w; whole=$whole; cutoff=$cut; cutoff18=$cut18; interior_only=$interior; supply=$sets}
}
Assert-Panel ((Get-Bag '105') -eq (Get-Bag '051') -and (Get-Bag '104') -ne (Get-Bag '051')) 'bag test'
Assert-Panel (@(Get-Pairs @{'012'=@('102','120')} @{'012'=@('210')}).Count -eq 1) 'no duplicate reference'
$worlds=@()
$inputs=@()
if ($Snapshot) { $saved=Read-PanelData "$PSScriptRoot/panel.json" }
else { $census=Read-PanelData 'reports/m3_transfer_gate_20261218/census.json' }
foreach ($w in 83..89) {
    if ($Snapshot) { $data=$saved.inputs[$w-83] }
    else {
        $stem=if ($w -eq 83) {'m2_sizing_w83'} elseif ($w -le 86) {'m2_motif_cycle'} else {'m3_fork_cycle'}
        $key="w${w}_s0"
        $path="artifacts/$stem/work/$key/lifetime"
        $hashes=@((Get-FileHash "$path/world_programs.json").Hash,(Get-FileHash "$path/summary.json").Hash)
        $expected=if ($w -eq 83) { @('1995A1B8BBCBAB19A895637857B7F924BFAC55A8E83C99E147DF686A7B744634','CA74DAB81142D8153F7BD15E9BB30F78DEF3DBA571CD4A713B98164E2B22076E') }
                  elseif ($w -le 86) { $census.M2.hashes[$key] } else { $census.M3.hashes[$key] }
        Assert-Panel (($expected -join '/') -eq ($hashes -join '/')) 'changed archive'
        $words=@((Read-PanelData "$path/world_programs.json") | ForEach-Object {$_.primitive_ids -join ''})
        $probe=(Read-PanelData "$path/summary.json").novel_composition.teacher_route -join ''
        $data=[ordered]@{world=$w; path=$path; sha256=$hashes; words=$words; probe=$probe}
    }
    Assert-Panel ($data.world -eq $w -and $data.words.Count -eq 364 -and @($data.words | Where-Object {$_ -notmatch '^([0-5]{1,5}|[0-5]{9})$'}).Count -eq 0) 'programs'
    if ($w -eq 83) {
        $m1=@((Read-PanelData "$PSScriptRoot/inputs/w83_s0/world_programs.json") | ForEach-Object {$_.primitive_ids -join ''} | Sort-Object)
        Assert-Panel (($m1 -join '/') -eq (($data.words | Where-Object Length -le 5 | Sort-Object) -join '/')) 'M1 short tasks'
    }
    $inputs+=$data
    $worlds+=Get-PanelSupply $data.words $data.probe $w
}
[ordered]@{study='M1-like short-only feasibility, no new examples'; worlds=$worlds; inputs=$inputs} | ConvertTo-Json -Depth 12
