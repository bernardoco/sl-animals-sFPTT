import os

import tonic
import pandas as pd
import numpy as np

data_path = './data/'


def read_dvs_128(filename):
    data_version, data_start, _ = tonic.io.read_aedat_header_from_file(filename)
    all_events = tonic.io.get_aer_events_from_file(filename, data_version, data_start)
    all_addr = all_events["address"]
    t = all_events["timeStamp"]

    x = (all_addr >> 8) & 0x007F
    y = (all_addr >> 1) & 0x007F
    p = all_addr & 0x1

    xytp = tonic.io.make_structured_array(x, y, t, p)
    shape = (128, 128)
    return shape, xytp


#create sliced dataset directory and path
os.makedirs(data_path + "sliced_recordings", exist_ok=True)
sliced_data_path = data_path + "sliced_recordings/"

#For each of the raw recordings: slice in 19 pieces and save to disk
for record_name in os.listdir("./data/recordings/"):
    record_name = record_name.removesuffix(".aedat")
    sensor_shape, events = read_dvs_128(data_path + 'recordings/' + record_name + '.aedat')

    #read the tag file
    tagfile = pd.read_csv(data_path + 'tags/' + record_name + '.csv')
    
    #define event boundaries for each class
    events_start = list(tagfile["startTime_ev"])
    events_end = list(tagfile["endTime_ev"])
    
    #create a list of arrays, separating the recording in 19 slices
    sliced_events = tonic.slicers.slice_events_at_indices(events, 
                                                            events_start, 
                                                            events_end)
    #save 19 separate events on disk
    for i, chosen_slice in enumerate(sliced_events):
        np.save(sliced_data_path + '{}_{}.npy'.format(
            record_name, str(i).zfill(2)), chosen_slice)
        
print('Slicing completed.\n')