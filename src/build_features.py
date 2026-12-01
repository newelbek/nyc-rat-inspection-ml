"""Clean raw data, join PLUTO and build leakage-safe features (DuckDB, low memory).
Every history feature uses only days strictly BEFORE the inspection day."""
import duckdb
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; RAW = ROOT/"data/raw"; OUT = ROOT/"data/processed"
def main():
    c = duckdb.connect(str(OUT/"work.duckdb"))
    c.execute(f"set memory_limit='4500MB'; set threads=3; set temp_directory='{ROOT}/data/tmp'; set preserve_insertion_order=false")
    log = []
    def note(step, t): log.append((step, c.sql(f"select count(*) from {t}").fetchall()[0][0])); print(*log[-1], flush=True)
    c.execute(f"""create or replace table r0 as select * from read_csv('{RAW}/rodent.csv',all_varchar=true,header=true,quote='"',escape='"')""")
    note("raw", "r0")
    c.execute("create or replace table r1 as select distinct * from r0"); note("exact duplicates removed", "r1")
    c.execute("""create or replace table r2 as select "JOB ID / CASE ID" job_id,
        strptime("INSPECTION DATE",'%m/%d/%Y %I:%M:%S %p') ts, "INSPECTION TYPE" itype, RESULT result,
        BOROUGH borough, nullif(trim(BBL),'') bbl, try_cast(LATITUDE as double) lat, try_cast(LONGITUDE as double) lon,
        NTA nta, try_cast("ZIP CODE" as int) zip from r1
        where "INSPECTION DATE" is not null""")
    note("missing date removed", "r2")
    c.execute("create or replace table r3 as select *, ts::date d from r2 where ts>='2010-01-01' and ts<'2026-12-01'")
    note("impossible or pre-2010 date removed", "r3")
    c.execute("""create or replace table r4 as select * replace(
        case when lat between 40.45 and 40.95 and lon between -74.30 and -73.65 then lat end as lat,
        case when lat between 40.45 and 40.95 and lon between -74.30 and -73.65 then lon end as lon)
        from r3 where regexp_matches(bbl,'^[1-5][0-9]{9}$') and substr(bbl,2,5)<>'00000'""")
    note("unusable BBL removed", "r4")
    c.execute("""create or replace table r as select *, substr(bbl,1,6) blk,
        case when result in ('Failed for Rat Activity','Failed for Rat Activity and Other Reason') then 1 else 0 end rat,
        case when result='Failed for Other Reason' then 1 else 0 end oth from r4""")
    def hist(key, name):
        c.execute(f"""create or replace table h_{name} as with day as (
          select {key} k, d, count(*) filter (itype in ('Initial','Compliance')) n, sum(rat) f, sum(oth) o,
            count(*) filter (itype='Treatments') t from r where {key} is not null group by 1,2)
          select k,d,
            coalesce(sum(n) over w365,0) n365, coalesce(sum(f) over w365,0) f365,
            coalesce(sum(n) over w90,0) n90, coalesce(sum(f) over w90,0) f90,
            coalesce(sum(n) over wall,0) nall, coalesce(sum(f) over wall,0) fall, coalesce(sum(o) over wall,0) oall,
            coalesce(sum(t) over w365,0) t365,
            date_diff('day', max(case when n>0 then d end) over wall, d) since_insp,
            date_diff('day', max(case when f>0 then d end) over wall, d) since_fail
          from day window
            w365 as (partition by k order by d range between interval 365 days preceding and interval 1 day preceding),
            w90 as (partition by k order by d range between interval 90 days preceding and interval 1 day preceding),
            wall as (partition by k order by d range between unbounded preceding and interval 1 day preceding)""")
        print("history", name, flush=True)
    hist("bbl","p"); hist("blk","b"); hist("nta","n")
    c.execute(f"""create or replace table pl as select lpad(split_part(bbl,'.',1),10,'0') bbl,
        any_value(landuse) landuse, any_value(left(bldgclass,1)) bldgclass, any_value(ownertype) ownertype,
        {','.join(f"max(try_cast({x} as double)) {x}" for x in "lotarea bldgarea comarea resarea retailarea numbldgs numfloors unitsres unitstotal lotfront lotdepth yearbuilt yearalter1 builtfar residfar proxcode bsmtcode".split())}
        from read_csv('{RAW}/pluto.csv',all_varchar=true,header=true) group by 1""")
    for t in ("r0","r1","r2","r3","r4"): c.execute(f"drop table {t}")
    c.execute('''create or replace table i as select * from r where itype='Initial'
                 qualify row_number() over (partition by bbl,d order by rat desc, ts)=1''')
    note("initial inspections, one per property-day", "i")
    c.execute("drop table if exists dummy"); c.execute("checkpoint")
    c.execute(f"""copy (
      select i.rat y, i.d, i.ts, i.bbl, i.borough, i.nta, i.zip, i.lat, i.lon,
        month(i.d) mon, dayofweek(i.d) dow, year(i.d) yr, (pl.bbl is not null)::int in_pluto,
        {','.join(f"p.{x} p_{x}" for x in "n365 f365 n90 f90 nall fall oall t365 since_insp since_fail".split())},
        {','.join(f"b.{x} b_{x}" for x in "n365 f365 n90 f90 t365 since_fail".split())},
        {','.join(f"n.{x} n_{x}" for x in "n365 f365 n90 f90 t365".split())},
        pl.* exclude (bbl)
      from i left join h_p p on p.k=i.bbl and p.d=i.d left join h_b b on b.k=i.blk and b.d=i.d
             left join h_n n on n.k=i.nta and n.d=i.d left join pl on pl.bbl=i.bbl
      order by i.d, i.bbl) to '{OUT}/model.parquet' (format parquet)""")
    print(log)
    c.execute(f"create or replace view m as select * from '{OUT}/model.parquet'")
    print(c.sql("select yr,count(*) n,round(avg(y),4) rate,round(avg(in_pluto),3) pluto,round(avg((p_nall>0)::int),3) has_hist from m group by 1 order by 1").fetchall())
    print("rows",c.sql("select count(*) from m").fetchall(), "dup initial same bbl+day", c.sql("select count(*)-count(distinct (bbl,d)) from r where itype='Initial'").fetchall())
    import json; (ROOT/"reports/cleaning_log.json").write_text(json.dumps(log))
if __name__ == "__main__": main()
