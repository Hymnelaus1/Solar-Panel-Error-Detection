import os
import exifread
import pandas as pd
import matplotlib.pyplot as plt
import simplekml

# --- CONFIG ---
PHOTO_FOLDER = "raw_thermal_images/T_folder"
OUTPUT_CSV = os.path.join(PHOTO_FOLDER, "dji_metadata.csv")
OUTPUT_KML = os.path.join(PHOTO_FOLDER, "dji_photos.kml")

def dms_to_dd(dms_tag, ref):
    """Convert EXIF GPS coordinates to decimal degrees."""
    dms = dms_tag.values
    degrees = float(dms[0].num) / float(dms[0].den)
    minutes = float(dms[1].num) / float(dms[1].den)
    seconds = float(dms[2].num) / float(dms[2].den)
    dd = degrees + (minutes / 60.0) + (seconds / 3600.0)
    if ref in ['S', 'W']:
        dd *= -1
    return dd

data = []
kml = simplekml.Kml()

for file in os.listdir(PHOTO_FOLDER):
    if file.lower().endswith(".jpg"):
        filepath = os.path.join(PHOTO_FOLDER, file)
        with open(filepath, 'rb') as f:
            tags = exifread.process_file(f, details=False)

            try:
                lat = dms_to_dd(tags['GPS GPSLatitude'], tags['GPS GPSLatitudeRef'].printable)
                lon = dms_to_dd(tags['GPS GPSLongitude'], tags['GPS GPSLongitudeRef'].printable)
            except KeyError:
                continue  # skip files without GPS

            altitude = None
            if 'GPS GPSAltitude' in tags:
                alt_value = tags['GPS GPSAltitude'].values[0]
                altitude = float(alt_value.num) / float(alt_value.den)

            capture_time = tags.get('EXIF DateTimeOriginal', None)
            capture_time = str(capture_time) if capture_time else None

            # Append to CSV list
            data.append({
                'filename': file,
                'latitude': lat,
                'longitude': lon,
                'altitude_m': altitude,
                'capture_time': capture_time
            })

            desc = f"""<![CDATA[
            <img src="{file}" width="400"><br>
            <b>Altitude:</b> {altitude} m<br>
            <b>Time:</b> {capture_time}
            ]]>"""
            kml.newpoint(name=file, coords=[(lon, lat)], description=desc)

# Save to CSV
df = pd.DataFrame(data)
df.to_csv(OUTPUT_CSV, index=False)
print(f"Metadata saved to {OUTPUT_CSV}")

kml.save(OUTPUT_KML)
print(f"KML map saved to {OUTPUT_KML}")

# Scatter plot of coordinates
plt.figure(figsize=(8, 6))
plt.scatter(df['longitude'], df['latitude'], c='blue', s=10)
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("DJI Drone Photo Locations - Solar Field")
plt.grid(True)
plt.show()
