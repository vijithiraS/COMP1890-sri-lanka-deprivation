# QGIS verification of the Python output (run in QGIS Python Console)
# exec(open('<path-to-output-folder>/qgis_check.py').read())
import os
from qgis.core import (QgsVectorLayer, QgsProject, QgsGraduatedSymbolRenderer, QgsStyle,
                       QgsClassificationQuantile)
from qgis.PyQt.QtCore import QTimer

FOLDER = '<path-to-output-folder>'
GPKG = os.path.join(FOLDER, 'dsd_deprivation_2012.gpkg')

for lyr in QgsProject.instance().mapLayersByName('DS Divisions - LDI 2012'):
    QgsProject.instance().removeMapLayer(lyr)
layer = QgsVectorLayer(GPKG, 'DS Divisions - LDI 2012', 'ogr')
QgsProject.instance().addMapLayer(layer)

# 1. geometry and attribute checks
feats = list(layer.getFeatures())
invalid = sum(1 for f in feats if not f.geometry().isGeosValid())
print('Features:', layer.featureCount())
print('CRS:', layer.crs().authid(), '-', layer.crs().description())
print('Invalid geometries:', invalid)
print('Null LDI values:', sum(1 for f in feats if f['ldi'] is None))

# 2. graduated symbology on the LDI (5 quantile classes)
renderer = QgsGraduatedSymbolRenderer('ldi')
renderer.setClassificationMethod(QgsClassificationQuantile())
renderer.updateClasses(layer, 5)
renderer.updateColorRamp(QgsStyle.defaultStyle().colorRamp('RdPu'))
layer.setRenderer(renderer)
layer.triggerRepaint()
iface.layerTreeView().refreshLayerSymbology(layer.id())
iface.setActiveLayer(layer)
iface.mapCanvas().setDestinationCrs(layer.crs())
iface.mapCanvas().setExtent(layer.extent())
iface.mapCanvas().refresh()

def grab():
    out = os.path.join(FOLDER, 'qgis_screenshot.png')
    iface.mainWindow().grab().save(out)
    print('Saved screenshot:', out)

QTimer.singleShot(4000, grab)
