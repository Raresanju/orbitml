# pipeline/parse.py
from datetime import datetime
from sgp4.api import Satrec

def _mean_motion_to_tle_string(obj):
    """
    Convert GP orbital elements JSON to SGP4 TLE format.
    Returns (line1, line2) if possible, else (None, None)
    
    TLE format is very strict about character positions.
    """
    try:
        norad_id = obj.get("NORAD_CAT_ID")
        if norad_id is None:
            return None, None
        
        # Parse epoch
        epoch_str = obj.get("EPOCH", "")
        if not epoch_str:
            return None, None
        
        epoch = datetime.fromisoformat(epoch_str.replace("Z", "+00:00"))
        year_short = epoch.year % 100
        
        # Day of year with fraction
        doy = epoch.timetuple().tm_yday
        day_fraction = (epoch.hour + epoch.minute/60.0 + epoch.second/3600.0) / 24.0
        epoch_day = doy + day_fraction
        
        # Orbital elements
        inc = obj.get("INCLINATION", 0)  # degrees
        raan = obj.get("RA_OF_ASC_NODE", 0)  # degrees
        ecc = obj.get("ECCENTRICITY", 0)  # 0.0 to 1.0
        argp = obj.get("ARG_OF_PERICENTER", 0)  # degrees
        meanan = obj.get("MEAN_ANOMALY", 0)  # degrees
        meanmotion = obj.get("MEAN_MOTION", 0)  # revs/day
        
        # Get classification and intl designator if available
        classification = obj.get("CLASSIFICATION_TYPE", "U")
        intl_desig = obj.get("OBJECT_ID", "")
        if intl_desig and len(intl_desig) >= 8:
            # Parse international designator like "1998-067A" or "2023-091ADX"
            parts = intl_desig.split("-")
            if len(parts) == 2:
                launch_year = parts[0][-2:]  # Last 2 digits
                # Extract launch number and piece (handle cases like "067A" or "067X" or "091ADX")
                launch_piece = ""
                launch_num_str = parts[1]
                # Find where digits end and letters begin (if any)
                for i, c in enumerate(launch_num_str):
                    if c.isalpha():
                        launch_piece = launch_num_str[i:]
                        launch_num_str = launch_num_str[:i]
                        break
                if not launch_piece:
                    launch_piece = "A"
                # Extract numeric part only
                launch_num_digits = ''.join(c for c in launch_num_str if c.isdigit())
                try:
                    launch_num = int(launch_num_digits) if launch_num_digits else 1
                except:
                    launch_num = 1
                launch_piece = launch_piece[:3]  # Max 3 chars
                intl_desig_formatted = f"{launch_year}{launch_num:03d}{launch_piece}"
            else:
                intl_desig_formatted = "64063C"  # Default (ISS)
        else:
            intl_desig_formatted = "64063C"  # Default (ISS)
        
        # TLE Line 1 format (based on real TLE analysis):
        # Real: "1 25544U 98067A   25131.53234606  .00016788  00000-0  30233-3 0  9995"
        # Pos:   123456789012345678901234567890123456789012345678901234567890123456789
        #        0        10        20        30        40        50        60     68
        
        sat_num_str = f"{int(norad_id):05d}"
        epoch_yy = f"{year_short:02d}"
        
        # Epoch day: must be exactly 12 chars for positions 20-31
        # Format: DDD.DDDDDDDD (3 digits + 1 decimal + 8 digits = 12)
        epoch_doy = f"{epoch_day:012.8f}"
        
        # Build Line 1 using exact positions from real TLE
        # 1 NNNNNC NNNNNAAA   NNNNN.NNNNNNNN  .NNNNNNNN  NNNNN-N  NNNNN-N N NNNN
        # After position 18, we have: epoch_yy (2) + epoch_doy (12) = 14 chars for 19-32
        # Position 32 should end epoch, 33 is space, 34-43 is derivative, etc.
        
        line1_base = (
            f"1 {sat_num_str}{classification} {intl_desig_formatted}   "  # 1-18
            f"{epoch_yy}{epoch_doy}"  # 19-32 (2+12=14 chars)
            f"  .00000000  00000-0  00000-0 0  999"  # 33-68
        )
        
        # Truncate/pad to exactly 68 characters
        line1_base = line1_base[:68].ljust(68)
        
        # Line 2 format (based on real TLE):
        # Real: "2 25544  51.6416 130.9420 0007487  26.5607 333.5852 15.49384740274946"
        # Format: 2 NNNNN  NN.NNNN NNN.NNNN NNNNNNN  NN.NNNN NNN.NNNN NN.NNNNNNNNNNNNNN
        
        ecc_int = min(int(ecc * 10000000 + 0.5), 9999999)
        ecc_str = f"{ecc_int:07d}"
        mean_motion_str = f"{meanmotion:011.8f}"
        
        line2_base = (
            f"2 {sat_num_str}  "  # 1-9
            f"{inc:7.4f} "  # 10-17 (7 chars + space = 8)
            f"{raan:8.4f} "  # 18-26 (8 chars + space = 9)
            f"{ecc_str}  "  # 27-35 (7 chars + 2 spaces = 9)
            f"{argp:7.4f} "  # 36-43 (7 chars + space = 8)
            f"{meanan:8.4f} "  # 44-52 (8 chars + space = 9)
            f"{mean_motion_str}"  # 53-63 (11 chars)
            f"00000"  # 64-68 (5 chars)
        )
        
        # Truncate/pad to exactly 68 characters
        line2_base = line2_base[:68].ljust(68)
        
        # Calculate checksums
        def tle_checksum(line):
            """Calculate TLE checksum (mod 10 of sum of digits, with '-'=1)"""
            total = 0
            for c in line[:68]:  # Checksum is for first 68 characters
                if c.isdigit():
                    total += int(c)
                elif c == '-':
                    total += 1
            return total % 10
        
        line1 = line1_base[:68] + str(tle_checksum(line1_base))
        line2 = line2_base[:68] + str(tle_checksum(line2_base))
        
        return line1, line2
    except Exception as e:
        print(f"[!] TLE generation error: {e}")
        return None, None


def parse_gp_json_to_tles(gp_json):
    """
    Input: JSON from CelesTrak GP API (with orbital elements)
    Output: tuple of (sats, name_map) where:
        - sats: list of (name, line1, line2)
        - name_map: dict mapping index to name
    """
    sats = []
    name_map = {}

    # The JSON is a list of orbital element objects
    for idx, obj in enumerate(gp_json):
        name = obj.get("OBJECT_NAME", "").strip()
        norad_id = obj.get("NORAD_CAT_ID", idx)
        
        # Use NORAD ID as key if available, otherwise use index
        map_key = norad_id if norad_id else idx
        name_map[map_key] = name
        
        # Try to extract TLE lines if present
        l1 = obj.get("TLE_LINE1")
        l2 = obj.get("TLE_LINE2")
        
        # If no TLE lines, try to generate them from orbital elements
        if not l1 or not l2:
            l1, l2 = _mean_motion_to_tle_string(obj)
        
        if not l1 or not l2:
            continue

        sats.append((name, l1.strip(), l2.strip()))

    print(f"[+] Parsed {len(sats)} satellites from GP JSON")
    return sats, name_map


def parse_iss_from_gp_json(gp_json):
    """
    Specifically parse ISS data from CelesTrak stations group.
    Returns (iss_sats, iss_name_map) or (None, None) if ISS not found.
    
    ISS NORAD IDs: 25544 (ISS), 48274 (ISS Deb), etc.
    """
    ISS_NORAD_IDS = {25544, 48274, 49261, 49518, 49519, 49520}  # Known ISS-related NORAD IDs
    ISS_NAMES = {'iss', 'zarya', 'zvezda', 'ida', 'mlm', 'nauka', 'prichal'}
    
    iss_sats = []
    iss_name_map = {}
    
    for idx, obj in enumerate(gp_json):
        name = obj.get("OBJECT_NAME", "").strip()
        norad_id = obj.get("NORAD_CAT_ID")
        
        # Check if this is ISS-related by NORAD ID or name
        is_iss = False
        if norad_id and norad_id in ISS_NORAD_IDS:
            is_iss = True
        if name and any(iss_name in name.lower() for iss_name in ISS_NAMES):
            is_iss = True
            
        if not is_iss:
            continue
            
        # Try to extract TLE lines
        l1 = obj.get("TLE_LINE1")
        l2 = obj.get("TLE_LINE2")
        
        if not l1 or not l2:
            l1, l2 = _mean_motion_to_tle_string(obj)
        
        if not l1 or not l2:
            continue
            
        iss_sats.append((name, l1.strip(), l2.strip()))
        iss_name_map[len(iss_sats) - 1] = name  # Use sequential index for name_map
        
        print(f"[+] Found ISS-related object: {name} (NORAD: {norad_id})")
    
    if iss_sats:
        print(f"[+] Parsed {len(iss_sats)} ISS-related objects")
        return iss_sats, iss_name_map
    else:
        print("[!] No ISS objects found in data")
        return None, None
