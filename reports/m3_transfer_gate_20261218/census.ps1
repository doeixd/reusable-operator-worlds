$ErrorActionPreference='Stop'
function Require-Condition($ok,$description) { if (!$ok) { throw $description } }
function Read-Record($path) { Get-Content -Raw -LiteralPath $path | ConvertFrom-Json -AsHashtable }
function Get-Triplets($seq) { for ($i=0;$i -lt 9;$i+=3) { $seq[$i..($i+2)] -join ',' } }
function Get-Windows($list,$n) {
  $words=@{}
  foreach ($word in $list) {
    for ($i=0;$i -le $word.Length-$n;$i++) { $words[$word.Substring($i,$n)]=$true }
  }
  return $words
}
function Get-Certificate($item,$alphabet) {
  if ($item.kept_wake_route -ne $false -or $item.enum_mse -ne $item.reservoir_mse) {return $false}
  foreach ($triple in Get-Triplets $item.route) { if ($triple -notin $alphabet) {return $false} }
  return $true
}
$trial=@{route=@(1,2,3,1,2,3,1,2,3);enum_mse=1.0;reservoir_mse=1.0;kept_wake_route=$false}
Require-Condition (Get-Certificate $trial @('1,2,3')) 'positive control'
Require-Condition (!(Get-Certificate $trial @('1,3,2'))) 'absent gram'
$trial.kept_wake_route=$true
Require-Condition (!(Get-Certificate $trial @('1,2,3'))) 'wake tie'
$trial.kept_wake_route=$false
$trial.reservoir_mse=0.9
Require-Condition (!(Get-Certificate $trial @('1,2,3'))) 'improving polish'
Require-Condition ((Get-Windows @('012345678') 6).ContainsKey('123456')) 'off-boundary window'
function Test-Split($ring) {
  $train=@()
  $novel=@()
  $known=@()
  foreach ($i in 0..5) {
    foreach ($j in 0,3) { foreach ($k in 4,5) {
      $train+=($ring[$i]+$ring[(($i+$j)%6)]+$ring[(($i+$j+$k)%6)])
      $train+=($ring[$i]+$ring[(($i+$k)%6)]+$ring[(($i+$j+$k)%6)])
    }}
    foreach ($j in 1,2) { foreach ($k in 1,2) {
      $a=$ring[$i]; $b=$ring[(($i+$j)%6)]; $c=$ring[(($i+$j+$k)%6)]
      $novel+=($a+$b+$c)
      $known+=($c+$b+$a)
    }}
  }
  Require-Condition ((@($train+$novel+$known) | Sort-Object -Unique).Count -eq 96) 'duplicate or overlap'
  $seen=Get-Windows $train 6
  $exposure=@{}
  $junctions=@{}
  foreach ($d in $train) {
    foreach ($offset in 0,3) { $exposure[$d.Substring($offset,6)]++ }
    foreach ($offset in 0..3) { $junctions[$d.Substring($offset,6)]++ }
  }
  Require-Condition ($exposure.Count -eq 24 -and @($exposure.Values | Where-Object {$_ -ne 4}).Count -eq 0) 'training join balance'
  foreach ($list in (,$train)+(,$novel)+(,$known)) {
    foreach ($i in 0,3,6) {
      $freq=@{}
      foreach ($p in $list) { $freq[$p.Substring($i,3)]++ }
      Require-Condition ($freq.Count -eq 6 -and @($freq.Values | Where-Object { $_ -ne ($list.Count/6) }).Count -eq 0) 'position balance'
    }
  }
  $leaks=0
  $extra=0
  foreach ($i in 0..23) {
    $p=$novel[$i]; $q=$known[$i]
    Require-Condition ($q -eq ($p.Substring(6)+$p.Substring(3,3)+$p.Substring(0,3))) 'reversal'
    foreach ($offset in 0,3) {
      $leaks += [int]$seen.ContainsKey($p.Substring($offset,6))
      Require-Condition ($exposure[$q.Substring($offset,6)] -eq 4) 'wrong reference'
      $extra += [int]($junctions[$q.Substring($offset,6)] -gt 4)
    }
  }
  return @{ring=$ring;novel_window_hits=$leaks;reference_extra_hits=$extra;distinct_complete=96}
}
function Read-Study($stem,$date,$commit,$first,$branches) {
$source="reports/$stem.json"
$doc=Read-Record $source
$arch="reports/${stem}_$date"
$status=Read-Record "$arch/exit.json"
$score=Read-Record "reports/${stem}_score.json"
$previous=Read-Record 'reports/m3_route_audit_20261218/audit.json'
$hash=(Get-FileHash $source).Hash.ToLower()
Require-Condition ($hash -eq $previous.inputs["reports\$stem.json"] -or $hash -eq $previous.inputs[$source]) 'study report changed'
Require-Condition ($doc.complete -and $doc.cells.Count -eq 9 -and $doc.protocol.git_commit -eq $commit -and $status.complete -and $status.exit_code -eq 0 -and $score.agrees_with_runner -and $score.report_protocol_sha256 -eq $doc.protocol_sha256 -and (Read-Record "$arch/manifest.json").protocol_sha256 -eq $doc.protocol_sha256) 'study archive'
$worlds=@{}
$audit=@()
$hashes=@{}
foreach ($w in $first..($first+2)) {
  foreach ($s in 0..2) {
    $key="w$($w)_s$s"
    $cell=$doc.cells[$key]
    $path="artifacts/$stem/work/$key/lifetime"
    $archive=Read-Record "artifacts/$stem/cells/$key.json"
    Require-Condition ($archive.complete -and $archive.stamp.protocol_sha256 -eq $doc.protocol_sha256 -and ($archive.record | ConvertTo-Json -Depth 50 -Compress) -ceq ($cell | ConvertTo-Json -Depth 50 -Compress)) "$key durable cell"
    $programs=Read-Record "$path/world_programs.json"
    $summary=Read-Record "$path/summary.json"
    $hashes[$key]=@((Get-FileHash "$path/world_programs.json").Hash,(Get-FileHash "$path/summary.json").Hash)
    Require-Condition ($cell.world -eq $w -and $cell.stream -eq $s -and $cell.scale -eq 1 -and $programs.Count -eq 364 -and $cell.deep_ids.Count -eq 48 -and $summary.cumulative_prequential_gaussian_log_loss -eq $cell.prequential) "$key identity"
    $map=@{}
    foreach ($p in $programs) { $map.Add($p.task_id,($p.primitive_ids -join '')) }
    $probe=($summary.novel_composition.teacher_route -join '')
    $stream=($map.Keys | Sort-Object | ForEach-Object { "$_=$($map[$_])" }) -join '/'
    if (!$s) { $anchor=$stream; $probe0=$probe }
    Require-Condition ($anchor -ceq $stream -and $probe -eq $probe0 -and $probe.Length -eq 9) "$key different task set"
    $motifs=@($cell.motifs | ForEach-Object {$_ -join ''})
    $standalone=@($map.Values | Where-Object Length -eq 3)
    Require-Condition ($motifs.Count -eq 6 -and ($standalone | Sort-Object -Unique).Count -eq 6 -and @($standalone | Where-Object {$_ -notin $motifs}).Count -eq 0) "$key length 3"
    foreach ($j in 0..47) {
      $id=$cell.deep_ids[$j]
      $word=$map[$id]
      Require-Condition ($word -eq ($cell.deep_programs[$j] -join '') -and $word.Length -eq 9) 'program alignment'
      foreach ($i in 0,3,6) { Require-Condition ($word.Substring($i,3) -in $standalone) 'standalone exposure' }
    }
    if (!$s) {
      $all=@($map.Values)+@($probe)
      $seen6=Get-Windows $all 6
      $seen3=Get-Windows $all 3
      $seen9=Get-Windows $all 9
      $novel=@(0,0,0)
      $holdouts=@()
      foreach ($a in $motifs) {foreach ($b in $motifs) {foreach ($c in $motifs) {
        $abc=$a+$b+$c
        if (!$seen9.ContainsKey($abc)) {
          $n=[int](!$seen6.ContainsKey($a+$b))+[int](!$seen6.ContainsKey($b+$c))
          $novel[$n]++
          if ($n -eq 2) { $holdouts+=$abc }
        }
      }}}
      $alternatives=@{}
      foreach ($m in $motifs) {
        $reordered=@()
        foreach ($i in 0..2) {foreach ($j in 0..2) {if ($i -ne $j) {
          $q= -join $m[$i,$j,(3-$i-$j)]
          if (!$seen3.ContainsKey($q)) { $reordered+=$q }
        }}}
        $alternatives[$m]=@($reordered | Sort-Object -Unique)
      }
      # Distinct motifs. Match one new junction to no new junctions
      # inside the same unordered trio. Use each trio at most once.
      $buckets=@{}
      $trios=@()
      foreach ($x in $motifs) { foreach ($y in $motifs) { foreach ($z in $motifs) {
        if ($x -eq $y -or $y -eq $z -or $x -eq $z) { continue }
        $word=$x+$y+$z
        if ($seen9.ContainsKey($word)) {continue}
        $group=(@($x,$y,$z) | Sort-Object) -join '-'
        if (!$buckets.ContainsKey($group)) { $buckets[$group]=@{old=@();fresh=@()} }
        $known=[int]$seen6.ContainsKey($x+$y)+[int]$seen6.ContainsKey($y+$z)
        if ($known -eq 1) { $buckets[$group].fresh+=$word }
        if ($known -eq 2) { $buckets[$group].old+=$word }
      }}}
      foreach ($bucket in ($buckets.Keys | Sort-Object)) {
        $v=$buckets[$bucket]
        if ($v.fresh.Count -and $v.old.Count) {
          $trios+=@{one=@($v.fresh | Sort-Object)[0];zero=@($v.old | Sort-Object)[0]}
        }
      }
      $freq=@{}
      foreach ($m in $motifs) { $freq[$m]=@($standalone | Where-Object {$_ -eq $m}).Count }
      $worlds["$w"]=@{proposed_split=(Test-Split @($motifs | Sort-Object));matched=$trios;standalone=$freq;distinct9=@($map.Values | Where-Object Length -eq 9 | Sort-Object -Unique).Count;exposed3=$seen3.Count;new_by_unseen_joins=$novel;both_new=$holdouts;unseen_permutations=$alternatives;probe=$probe}
    }
    foreach ($name in $branches) {
      $b=$cell.branches[$name]
      $mining=if ($b.Contains('mining')) {$b.mining} else {$cell.mining}
      $dict=@($mining.alphabet | ForEach-Object {$_ -join ','})
      Require-Condition ($dict.Count -eq 12 -and @($dict | Sort-Object -Unique).Count -eq $dict.Count -and $b.deep.Count -eq 48 -and $b.deep_routes.Count -eq 48) "$key $name dimensions"
      $counts=@($dict | ForEach-Object {$mining.top_grams[$_]})
      Require-Condition ($counts.Count -eq 12) 'counts length'
      foreach ($ix in 1..11) { Require-Condition (($null -eq $counts[$ix] -and $ix -ge 7) -or ($counts[$ix] -ge 3 -and ($null -eq $counts[$ix-1] -or $counts[$ix] -le $counts[$ix-1]))) 'frequency order' }
      $totalPolish=0
      $cert=@(0,0,0)
      $solved=0
      $alsoSolved=@(0,0,0)
      $worstRank=0
      $exceptions=@()
      $i=0
      foreach ($id in $cell.deep_ids) {
        $r=$b.deep_routes[$id]
        Require-Condition ($r.kept_wake_route -is [bool] -and $r.route.Count -eq 9 -and $r.enum_evaluations -eq [Math]::Pow($dict.Count,3) -and $null -ne $r.enum_mse -and $null -ne $r.reservoir_mse -and [double]::IsFinite($r.enum_mse) -and [double]::IsFinite($r.reservoir_mse) -and $r.enum_mse -ge $r.reservoir_mse -and $b.deep.Contains($id) -and [double]::IsFinite($b.deep[$id])) "$key $id scores"
        $solved+=[int]($b.deep[$id] -lt 0.20)
        $totalPolish+=$r.polish_evaluations
        $j=0
        foreach ($k in 5,6,12) {
          $ok=Get-Certificate $r $dict[0..([Math]::Min($k,$dict.Count)-1)]
          $cert[$j]+=[int]$ok
          if ($ok -and $b.deep[$id] -lt 0.20) { $alsoSolved[$j]++ }
          if ($ok -and $k -eq 12) {
            foreach ($gram in Get-Triplets $r.route) { $worstRank=[Math]::Max($worstRank,1+[array]::IndexOf($dict,$gram)) }
          }
          if ($k -eq 6 -and !$ok) { $exceptions+=@{id=$id;index=$i;kept=$r.kept_wake_route;improved=($r.enum_mse -gt $r.reservoir_mse);solved=($b.deep[$id] -lt 0.20);route=$r.route} }
          $j++
        }
        $i++
      }
      $audit+=@{key=$key;branch=$name;certified_5_6_12=$cert;solved=$solved;certified_solved=$alsoSolved;max_rank=$worstRank;enumPerTask=[Math]::Pow($dict.Count,3);polish=$totalPolish;counts=$counts;exceptions6=$exceptions}
    }
  }
}
@{status='exploratory development records only';source_sha256=$hash;hashes=$hashes;worlds=$worlds;branches=$audit}
}
$result=@{M3=(Read-Study 'm3_fork_cycle' '20261029' '3ba6f30' 87 @('CYC','FCYC')); M2=(Read-Study 'm2_motif_cycle' '20261027' '71c77f5' 84 @('CYC'))}
$result | ConvertTo-Json -Depth 14 -Compress
