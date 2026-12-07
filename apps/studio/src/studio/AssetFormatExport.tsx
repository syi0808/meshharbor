import { useState } from 'react';
import { Button } from '@/components/ui/button';
import { Dialog, DialogClose, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle, DialogTrigger } from '@/components/ui/dialog';
import { Field, FieldDescription, FieldLabel } from '@/components/ui/field';
import { NativeSelect, NativeSelectOption } from '@/components/ui/native-select';
import type { ModelFormat } from './types';

const formats: Record<ModelFormat, string> = {
  glb: 'GLB', gltf: 'glTF', fbx: 'FBX', obj: 'OBJ', stl: 'STL', usdz: 'USDZ', '3mf': '3MF',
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
        {format === 'stl' || format === '3mf' ? <FieldDescription>Local conversion exports geometry only, without materials or textures.</FieldDescription>
          : format === 'obj' ? <FieldDescription>Local OBJ exports include materials and textures in a ZIP.</FieldDescription> : null}
      </Field>
      <DialogFooter>
        <DialogClose asChild><Button variant="outline">Cancel</Button></DialogClose>
        <DialogClose asChild><Button disabled={disabled} onClick={() => onExport(format)}>Download {formats[format]}</Button></DialogClose>
      </DialogFooter>
    </DialogContent>
  </Dialog>;
}
