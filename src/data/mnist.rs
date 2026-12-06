use std::fmt::Error;
use std::fs::File;
use std::path::Path;
use std::{fs, io};

struct Mnist {
    images : Vec<u8>,
    labels : Vec<u8>,
    rows : usize,
    cols : usize,
}

pub fn load_dataset(data_path : &Path, label_path : &Path) -> Result<Mnist, std::io::Error> {

    // Read data file
    let data_file = fs::read(data_path)
        .expect("Error reading the data file.");

    // Read label file
    let label_file = fs::read(label_path)
        .expect("Error reading the label file.");


    // Read data file metadata
    let images_magic_number = u32::from_be_bytes(data_file[0..4].try_into().unwrap());
    let n_images = u32::from_be_bytes(data_file[4..8].try_into().unwrap());
    let rows = u32::from_be_bytes(data_file[8..12].try_into().unwrap());
    let cols = u32::from_be_bytes(data_file[12..16].try_into().unwrap());

    // Read label file metadata
    let labels_magic_number = u32::from_be_bytes(label_file[0..4].try_into().unwrap());
    let n_labels = u32::from_be_bytes(label_file[4..8].try_into().unwrap());

    // Read images


    // Read labels
    let labels = &label_file[8..];

}

