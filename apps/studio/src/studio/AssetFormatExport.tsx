import { useState } from 'react';
import { Button } from '@/components/ui/button';
import { Dialog, DialogClose, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle, DialogTrigger } from '@/components/ui/dialog';
import { Field, FieldDescription, FieldLabel } from '@/components/ui/field';
import { NativeSelect, NativeSelectOption } from '@/components/ui/native-select';
import type { ModelFormat } from './types';

const formats: Record<ModelFormat, string> = {
  glb: 'GLB', gltf: 'glTF', fbx: 'FBX', obj: 'OBJ', stl: 'STL', usdz: 'USDZ', '3mf': '3MF',
};

const preservation: Record<ModelFormat, string> = {
  glb: 'GLB embeds materials and textures. Converting from FBX cannot restore missing maps or guarantee the same shading.',
  gltf: 'Self-contained glTF keeps embedded GLB textures and material factors. FBX materials may be approximated.',
  fbx: 'FBX embeds supported textures, but metallic and roughness maps can look different in other tools.',
  obj: 'Local OBJ exports include materials and textures in a ZIP. Some readers ignore PBR maps in the MTL file.',
  usdz: 'USDZ packages supported textures. Material graphs and shading may change during conversion.',
  stl: 'Local conversion exports geometry only in millimeters, without materials or textures.',
  '3mf': 'Local conversion exports geometry only in millimeters, without materials or textures.',
};

export function AssetFormatExport({ original, disabled, onExport }: {
  original: 'fbx' | 'glb';
  disabled: boolean;
  onExport: (format: ModelFormat) => void;
}) {
  const [format, setFormat] = useState<ModelFormat>(original === 'glb' ? 'gltf' : 'glb');
  const localBlender = !(original === 'glb' && format === 'gltf');

  return <Dialog>
    <DialogTrigger asChild><Button variant="secondary" size="sm" disabled={disabled}>Convert &amp; export</Button></DialogTrigger>
    <DialogContent>
      <DialogHeader>
        <DialogTitle>Convert &amp; export</DialogTitle>
        <DialogDescription>Download this model version in another format without generating it again or changing the stored model.</DialogDescription>
      </DialogHeader>
      <Field>
        <FieldLabel htmlFor="asset-export-format">File format</FieldLabel>
        <NativeSelect id="asset-export-format" className="w-full" value={format} onChange={event => {
          const selected = Object.keys(formats).find(choice => choice === event.target.value) as ModelFormat | undefined;
          if (selected) setFormat(selected);
        }}>
          {Object.entries(formats).filter(([id]) => id !== original).map(([id, label]) => <NativeSelectOption key={id} value={id}>{label}</NativeSelectOption>)}
        </NativeSelect>
        {localBlender && <FieldDescription>If the format isn't already stored, MeshHarbor converts it locally with Blender 4.2 or later. No add-on is needed.</FieldDescription>}
        <FieldDescription aria-live="polite">{preservation[format]}
          {format !== 'glb' && format !== 'gltf' && ' Prefer GLB or glTF for material fidelity.'}
        </FieldDescription>
      </Field>
      <DialogFooter>
        <DialogClose asChild><Button variant="outline">Cancel</Button></DialogClose>
        <DialogClose asChild><Button disabled={disabled} onClick={() => onExport(format)}>Download {formats[format]}</Button></DialogClose>
      </DialogFooter>
    </DialogContent>
  </Dialog>;
}
