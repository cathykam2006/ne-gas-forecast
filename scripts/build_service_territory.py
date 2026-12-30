"""Builds the Massachusetts gas service-territory files used by the app's map.

Inputs
  * Town boundaries: MassGIS "Municipalities" shapefile, TOWNSSURVEY_POLYM_GENCOAST (351 cities and towns)
    https://www.mass.gov/info-details/massgis-data-municipalities
    simplified first with mapshaper (keeps shared borders intact):
      mapshaper TOWNSSURVEY_POLYM_GENCOAST.shp -simplify 2.5% weighted keep-shapes -filter-islands min-area=0.15km2 -proj wgs84 \
        -filter-fields TOWN,TOWN_ID -o format=geojson precision=0.0001 towns.geojson
  * Gas company by town: MassGIS "Public Utility Service Providers" (January 2026; source: Massachusetts
    DPU, October 2025), layer TOWNS_POLY_V_GAS. Transcribed below, as published.
    https://www.mass.gov/info-details/massgis-data-public-utility-service-providers
  * Colonial division: DPU's "National Grid Gas Cities and Towns" list. MassGIS shows these towns as Boston Gas,
    but the former Colonial Gas area still has its own GAF and LDAF.
    https://www.mass.gov/doc/nationalgridgascitiesandtownslistpdf/download

Outputs: data/processed/ma_towns.geojson, data/processed/ma_gas_territory.csv

    python scripts/build_service_territory.py towns.geojson
"""
import csv
import json
import sys
from pathlib import Path

from shapely.geometry import shape

OUT = Path(__file__).resolve().parents[1] / "data" / "processed"

BOSTON, COLONIAL = "National Grid – Boston Gas", "National Grid – Colonial Gas"
NSTAR, EGMA = "Eversource – NSTAR Gas", "Eversource Gas of MA"
BERKSHIRE, LIBERTY, UNITIL = "Berkshire Gas", "Liberty", "Unitil – Fitchburg Gas"
HOLYOKE, WESTFIELD = "Holyoke Gas & Electric (municipal)", "Westfield Gas & Electric (municipal)"
MIDDLEBOROUGH, WAKEFIELD = "Middleborough Gas & Electric (municipal)", "Wakefield Gas & Light (municipal)"

ONE = {
    BOSTON: """Leominster, Lancaster, Clinton, Dudley, Oxford, Webster, Spencer, North Brookfield, East Brookfield,
        Southbridge, Brookfield, Warren, West Brookfield, Boxborough, Acton, Sudbury, Concord, Weston, Lincoln, Bedford,
        Wellesley, Newton, Waltham, Lexington, Burlington, Belmont, Watertown, Woburn, Winchester, Arlington, Norwood,
        Whitman, Weymouth, Rockland, Cohasset, Marblehead, Hingham, Hull, Swampscott, Nahant, Lynn, Winthrop, Saugus,
        Chelsea, Revere, Quincy, Abington, Braintree, Brookline, Milton, Everett, Malden, Melrose, Stoneham, Medford,
        Reading, North Reading, Haverhill, Merrimac, Amesbury, Georgetown, West Newbury, Groveland, Boxford, Middleton,
        Lynnfield, Peabody, Danvers, Salem, Topsfield, Rowley, Newbury, Ipswich, Hamilton, Wenham, Beverly,
        Manchester-by-the-Sea, Essex, Salisbury, Newburyport, Wilmington, Tewksbury, Billerica, Lowell, Dracut,
        Chelmsford, Carlisle, Westford, Tyngsborough, Littleton, Dunstable, Shirley, Pepperell, Groton, Ayer, Harvard,
        Rockport, Gloucester, Sandwich, Wareham, Bourne, Falmouth, Barnstable, Mashpee, Dennis, Yarmouth, Brewster,
        Eastham, Orleans, Harwich, Chatham""",
    EGMA: """Wilbraham, Hampden, East Longmeadow, Ludlow, Granby, South Hadley, Longmeadow, Chicopee, Springfield, Agawam,
        West Springfield, Easthampton, Northampton, Southwick, Monson, Palmer, Millis, Medway, Franklin, Attleboro,
        Walpole, Medfield, Norfolk, Dover, Sharon, Foxborough, Mansfield, Norton, Dighton, Rehoboth, Seekonk, Taunton,
        Berkley, Lakeville, East Bridgewater, Hanover, Halifax, Plympton, Pembroke, Scituate, Norwell, Bridgewater,
        Raynham, West Bridgewater, Brockton, Holbrook, Randolph, Avon, Easton, Stoughton, Canton, North Andover, Methuen,
        Lawrence, Andover, Mendon, Marshfield, Duxbury""",
    NSTAR: """Shrewsbury, Boylston, Grafton, Auburn, Sutton, Millbury, Worcester, West Boylston, Sterling, Holden,
        Hopedale, Milford, Hopkinton, Southborough, Hudson, Stow, Maynard, Ashland, Framingham, Sherborn, Holliston,
        Needham, Westwood, Dedham, Freetown, Rochester, Mattapoisett, Marion, Carver, Fairhaven, Acushnet, New Bedford,
        Cambridge, Marlborough, Westborough, Northborough, Berlin, Bolton, Northbridge, Uxbridge, Upton, Millville,
        Kingston, Plymouth""",
    BERKSHIRE: """Montague, Amherst, Sunderland, Hadley, Hatfield, Whately, Deerfield, Greenfield, Stockbridge, Lenox,
        Pittsfield, Dalton, Lee, Williamstown, Cheshire, Lanesborough, Great Barrington, West Stockbridge, Clarksburg,
        North Adams, Adams""",
    LIBERTY: "Blackstone, North Attleborough, Plainville, Somerset, Swansea, Westport, Fall River",
    UNITIL: "Westminster, Fitchburg, Ashby, Townsend, Gardner",
    HOLYOKE: "Holyoke",
    WESTFIELD: "Westfield",
}
TWO = {   # towns the DPU lists under two companies
    "Lunenburg": [BOSTON, UNITIL], "Leicester": [NSTAR, BOSTON], "Bellingham": [EGMA, LIBERTY],
    "Wayland": [NSTAR, BOSTON], "Natick": [NSTAR, BOSTON], "Wrentham": [EGMA, LIBERTY],
    "Dartmouth": [NSTAR, LIBERTY], "Middleborough": [MIDDLEBOROUGH, NSTAR], "Hanson": [EGMA, BOSTON],
    "Boston": [NSTAR, BOSTON], "Wakefield": [WAKEFIELD, BOSTON], "Somerville": [NSTAR, BOSTON],
}
NONE = """Gill, Northfield, Erving, Wendell, Warwick, Shutesbury, Pelham, Belchertown, Leverett, Williamsburg, Conway,
    Colrain, Shelburne, Leyden, Bernardston, Buckland, Ashfield, Heath, Charlemont, Hawley, Granville, Huntington,
    Chesterfield, Russell, Montgomery, Goshen, Westhampton, Southampton, Ashburnham, Douglas, Princeton, Paxton, Rutland,
    Hubbardston, Barre, New Braintree, Oakham, Sturbridge, Charlton, Wales, Holland, Brimfield, Hardwick, Petersham, Ware,
    New Salem, Orange, Royalston, Athol, Phillipston, Winchendon, Templeton, Gosnold, Aquinnah, West Tisbury, Chilmark,
    Tisbury, Oak Bluffs, Edgartown, New Marlborough, Washington, Monterey, Tyringham, New Ashford, Hancock, Richmond,
    Sheffield, Alford, Mount Washington, Egremont, Plainfield, Rowe, Windsor, Savoy, Florida, Monroe, Worthington, Chester,
    Blandford, Tolland, Middlefield, Peru, Hinsdale, Becket, Otis, Sandisfield, Cummington, Wellfleet, Truro,
    Provincetown, Nantucket"""
COLONIAL_TOWNS = """Barnstable, Bourne, Brewster, Chatham, Dennis, Eastham, Falmouth, Harwich, Mashpee, Orleans, Sandwich,
    Wareham, Yarmouth, Billerica, Chelmsford, Dracut, Dunstable, Lowell, North Reading, Pepperell, Tewksbury,
    Tyngsborough, Westford, Wilmington"""
NAME = {"MANCHESTER": "Manchester-by-the-Sea", "MANCHESTER-BY-THE-SEA": "Manchester-by-the-Sea"}


def names(text):
    return [" ".join(n.split()) for n in text.split(",")]


def assignments():
    rows = {}
    def put(town, companies):
        if town in rows:
            raise SystemExit(f"{town} listed twice")
        rows[town] = companies
    for company, text in ONE.items():
        for t in names(text):
            put(t, [company])
    for t, cs in TWO.items():
        put(t, cs)
    for t in names(NONE):
        put(t, [])
    for t in names(COLONIAL_TOWNS):
        if rows[t] != [BOSTON]:
            raise SystemExit(f"{t}: on the Colonial list but not a Boston Gas town")
        rows[t] = [COLONIAL]
    return rows


def main(src):
    gj, rows = json.loads(Path(src).read_text()), assignments()
    feats, geom = [], {}
    for f in gj["features"]:
        raw = f["properties"]["TOWN"].strip()
        town = NAME.get(raw.upper(), raw.title())
        feats.append({"type": "Feature", "id": town, "properties": {}, "geometry": f["geometry"]})
        geom[town] = shape(f["geometry"])
    if set(geom) != set(rows) or len(rows) != 351:
        raise SystemExit(f"names do not match: {sorted(set(geom) ^ set(rows))}, {len(rows)} assigned")
    # shade 0/1/2: neighbouring towns get different tints of their company's color, so each one stands out
    order = sorted(geom, key=lambda t: -geom[t].area)
    near = {t: [u for u in geom if u != t and geom[t].intersects(geom[u])] for t in geom}
    shade = {}
    for t in sorted(order, key=lambda t: -len(near[t])):
        used = [shade[u] for u in near[t] if u in shade]
        shade[t] = min(range(3), key=lambda s: (used.count(s), s))
    feats.sort(key=lambda f: f["id"])
    (OUT / "ma_towns.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats},
                                                     separators=(",", ":")), encoding="utf-8")
    with open(OUT / "ma_gas_territory.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["town", "company", "company2", "shade", "lon", "lat"])
        for t in sorted(rows):
            g = geom[t]
            big = max(g.geoms, key=lambda p: p.area) if g.geom_type == "MultiPolygon" else g
            p = big.representative_point()
            cs = rows[t] + ["", ""]
            w.writerow([t, cs[0], cs[1], shade[t], round(p.x, 4), round(p.y, 4)])
    print(f"351 towns: {sum(1 for c in rows.values() if c)} with gas service, "
          f"{sum(1 for c in rows.values() if len(c) == 2)} with two companies")


if __name__ == "__main__":
    main(sys.argv[1])
