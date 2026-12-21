# Independent cross-check. Uses the original sizing reports and snapshot, never audit.ps1.
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
function Read-Saved($file) { Get-Content -Raw -LiteralPath $file | ConvertFrom-Json -AsHashtable }
function Confirm-Check($ok,$message) { if (!$ok) { throw $message } }
$out = Read-Saved "$PSScriptRoot/audit.json"
foreach ($s in 0,1) {
    $key = "w83_s$s"
    $summary = $out.streams[$s]
    $dir = "$PSScriptRoot/inputs/$key"
    $doc = Read-Saved "reports/m1_sizing/$key.json"
    $tasks = Read-Saved "$dir/world_programs.json"
    $wake = Read-Saved "$dir/hard_routes.json"
    $d = $doc.deep_test
    $whole = @{}
    $wakeCounts = @{}
    $with332 = 0
    foreach ($t in $tasks) {
        $w = $t.primitive_ids
        if (($w -join '-') -match '3-3-2') { $with332++ }
        if ($w.Length -eq 3) {
            $whole[($w -join '')]++
            $wakeCounts[(-join ($wake[$t.task_id] | ForEach-Object {[char](65+$_)}))]++
        }
    }
    $raw = @($wakeCounts.Keys | Where-Object {$wakeCounts[$_] -ge 3} | Sort-Object @{Expression={$wakeCounts[$_]};Descending=$true},{$_} | Select-Object -First 6)
    $expected = @{}
    foreach ($motif in $whole.Keys) {
        $expected[$motif] = -join ($motif.ToCharArray() | ForEach-Object {[char](65+$d.slot_of[[string]$_])})
    }
    if (!$s) {
        Confirm-Check ($d.shallow_routes_equal_mapped -eq 192 -and $whole.Count -eq 6) 'stream 0'
    } else {
        # Enumerate possible allocations of exceptions across the 9 standalone
        # targets, 20 embedded targets and 163 remaining tasks. Relax all
        # constraints except the totals, one hit per route and the omitted count.
        $u = $whole['332']
        $v = $with332-$u
        $z = $d.top_grams['10,4,4']
        $other = 192-$d.shallow_routes_equal_mapped-$z
        $mapped = $d.motif_images[4] -join ','
        Confirm-Check (($doc.motifs[4] -join '') -eq '332' -and $mapped -eq '11,11,3' -and !$d.top_grams.Contains($mapped)) 'omission'
        $cap = @($d.top_grams.Values | Sort-Object)[0]
        Confirm-Check ($other -eq 2 -and $z -eq 29 -and $cap -eq 3 -and $u -eq 9 -and $v -eq 20) 'constraints'
        $expected['332']='KEE'
        $cases = 0
        $leastAlt = 100
        $leastOther = 100
        for ($a=0; $a -le $u; $a++) {
            for ($b=0; $b -le $v; $b++) {
                if ($a+$b -gt $z) { continue }
                for ($i=0; $i -le $other; $i++) {
                    for ($j=0; $j -le $other-$i; $j++) {
                        $leftU=$u-$a-$i
                        $leftV=$v-$b-$j
                        if ($leftU -lt 0 -or $leftV -lt 0 -or $leftU+$leftV -gt $cap) { continue }
                        $cases++
                        $leastAlt=[math]::Min([int]$leastAlt,[int]$a)
                        $outside=($z-$a-$b)+($other-$i-$j)
                        foreach ($m in $whole.Keys) {
                            $min = if ($m -eq '332') { $a } else { $whole[$m]-$outside }
                            if ($m -ne '332') { $leastOther = [math]::Min([int]$leastOther,[int]$min) }
                            Confirm-Check ($min -ge 3 -and ($min -gt $leftU -or ($min -eq $leftU -and $expected[$m] -clt 'LLD'))) 'rank lost'
                        }
                    }
                }
            }
        }
        Confirm-Check ($cases -gt 0 -and $leastAlt -eq 4 -and $leastOther -eq 3) 'empty or incorrect bounds'
        "Stream 1 allocation cases $cases, minimum alternate $leastAlt and minimum other $leastOther"
    }
    # Build the entire set of programs independently of mined-alphabet order.
    $possible = [Collections.Generic.HashSet[string]]::new()
    foreach ($x in $expected.Values) { foreach ($y in $expected.Values) { foreach ($z in $expected.Values) {
        [void]$possible.Add($x+$y+$z)
    }}}
    Confirm-Check ($possible.Count -eq 216) 'whole dictionary'
    $hits=0
    $better=0
    $equal=0
    $worse=@()
    $i=0
    foreach ($r in $d.deep) {
        $stored=$summary.rows[$i]
        $i++
        $winner=-join ($r.MINED.route | ForEach-Object {[char](65+$_)})
        Confirm-Check ($possible.Contains($winner) -and $stored.in_whole_six -and ($r.MINED.route -join '/') -eq ($r.MINED.enum_route -join '/')) 'coverage'
        $rawHit=$winner.Substring(0,3) -in $raw -and $winner.Substring(3,3) -in $raw -and $winner.Substring(6,3) -in $raw
        Confirm-Check ($rawHit -eq $stored.in_wake_six) 'wake coverage'
        $hits += [int]$rawHit
        $q=$r.MINED.query_nmse
        $ref=$r.MAPPED.query_nmse
        Confirm-Check ($q -eq $stored.mined -and $ref -eq $stored.mapped -and $q -lt .20 -and $r.INCUMBENT.query_nmse -ge .20 -and $r.RANDOM.query_nmse -ge .20) 'query'
        if ($q -gt $ref) { $worse+=$i } elseif ($q -lt $ref) { $better++ } else { $equal++ }
    }
    Confirm-Check ($i -eq 24 -and $hits -eq $summary.raw_hits -and $better -eq $summary.better -and $equal -eq $summary.equal -and $worse.Count -eq $summary.worse) 'totals'
    "$key verified $i whole hits, $hits wake hits, $better better, $equal equal, worse indices [$($worse -join ',')]"
}
