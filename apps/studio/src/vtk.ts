interface Dims {
  nx: number;
  ny: number;
  nz: number;
}

/**
 * Packs fields into a VTK XML image (.vti) with raw appended data. One cell is one unit; velocity
 * is relative to the incoming air and pressure is the pressure coefficient.
 */
export function vtkImage(
  { nx, ny, nz }: Dims,
  { flow, sdf, doubt }: { flow: Float32Array; sdf: Float32Array; doubt: Float32Array },
): Blob {
  const velocity = new Float32Array(sdf.length * 3);
  const pressure = new Float32Array(sdf.length);
  for (let i = 0; i < sdf.length; i++) {
    velocity.set(flow.subarray(i * 4, i * 4 + 3), i * 3);
    pressure[i] = flow[i * 4 + 3];
  }
  const arrays = [
    { name: "velocity", components: 3, data: velocity },
    { name: "pressure", components: 1, data: pressure },
    { name: "doubt", components: 1, data: doubt },
    { name: "distance", components: 1, data: sdf },
  ];
  let offset = 0;
  const entries = arrays.map(({ name, components, data }) => {
    const entry = `<DataArray type="Float32" Name="${name}" NumberOfComponents="${components}" format="appended" offset="${offset}"/>`;
    offset += 4 + data.byteLength;
    return entry;
  });
  const extent = `0 ${nx} 0 ${ny} 0 ${nz}`;
  const head = `<?xml version="1.0"?>
<VTKFile type="ImageData" version="0.1" byte_order="LittleEndian" header_type="UInt32">
<ImageData WholeExtent="${extent}" Origin="0 0 0" Spacing="1 1 1">
<Piece Extent="${extent}"><CellData Vectors="velocity" Scalars="pressure">
${entries.join("\n")}
</CellData></Piece></ImageData>
<AppendedData encoding="raw">_`;
  const body = arrays.flatMap(({ data }) => [
    Uint32Array.of(data.byteLength),
    data as Float32Array<ArrayBuffer>,
  ]);
  return new Blob([head, ...body, "</AppendedData></VTKFile>"]);
}
