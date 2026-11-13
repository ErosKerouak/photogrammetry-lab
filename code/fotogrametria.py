"""Rotinas transparentes para o estudo de geometria fotogramétrica (UFPR, 2026).

Todas as distâncias de terreno estão em metros. No sensor, coordenadas e focal em mm.
Os parâmetros de orientação exterior são tratados como fixos conforme o enunciado.

Convenções das aulas de Aquisição de Dados Espaciais (Mitishita):
- Rotações passivas Rx, Ry, Rz; M = Rz(kappa) @ Ry(phi) @ Rx(omega).
- Equações de colinearidade: q = M @ (P - C), modo `direct`.
- Distorções radial e descentrada avaliadas no ponto OBSERVADO em mm,
  com coordenadas relativas ao ponto principal (x0, y0).

A convenção deve ainda ser validada com medidas de pontos de verificação
nas fotografias originais. A coerência de ida-e-volta NÃO valida o modelo.
"""
from dataclasses import dataclass
from pathlib import Path
from itertools import combinations
import warnings
import numpy as np
import pandas as pd

IMAGE_IDS = ('I_264','I_265','I_266','I_356','I_357','I_358','I_574','I_575')

@dataclass(frozen=True)
class Camera:
    width: int = 11608
    height: int = 8708
    pixel_mm: float = 0.0046
    f_mm: float = 50.0
    xp_mm: float = -0.208
    yp_mm: float = 0.046
    k1: float = -0.15596010e-4
    k2: float = +0.40695434e-8
    k3: float = 0.0
    p1: float = +0.29926884e-5
    p2: float = -0.70262407e-6

CAM = Camera()

CHECK_POINTS = pd.DataFrame([
    (33, 1373.022, 873.959, 2.338),
    (35, 1509.091, 919.975, 2.586),
    (36, 1338.604, 1362.036, 3.757),
], columns=['id','X','Y','Z'])

def root_from_cwd():
    """Procura POE no diretório de execução e no pai (projeto / notebooks)."""
    for root in (Path.cwd(),Path.cwd().parent):
        if list(root.glob('Pa_exte_trabalho*.txt')):
            return root
    raise FileNotFoundError('Coloque os notebooks em practical_work/ (ou sua subpasta) e mantenha o arquivo Pa_exte_trabalho.txt na raiz.')

def load_eop(root=None):
    root=Path(root) if root is not None else root_from_cwd()
    files=sorted(root.glob('Pa_exte_trabalho*.txt'))
    if not files: raise FileNotFoundError(f'Arquivo Pa_exte_trabalho*.txt ausente em {root}')
    mapping={'IMAGEM':'image','XO(METROS)':'X0','YO(METROS)':'Y0','ZO(METROS)':'Z0',
             'OMEGA(RADIANOS)':'omega','PHI(RADIANOS)':'phi','KAPPA(RADIANOS)':'kappa'}
    eop=pd.read_csv(files[0],sep=r'\s+').rename(columns=mapping)
    cols=['image','X0','Y0','Z0','omega','phi','kappa']
    if any(c not in eop.columns for c in cols):
        raise ValueError('Cabeçalho dos EOPs inesperado. Verifique separadores, nomes e unidades.')
    eop=eop[cols].copy()
    eop['image']=eop['image'].str.upper()
    for c in cols[1:]: eop[c]=pd.to_numeric(eop[c],errors='raise')
    if len(eop)!=8 or set(eop.image)!=set(IMAGE_IDS) or not eop.image.is_unique:
        raise ValueError('Esperados exatamente os 8 IDs distintos do enunciado.')
    return eop.set_index('image').loc[list(IMAGE_IDS)]

def pixel_to_mm(col,row,camera=CAM):
    col,row=np.broadcast_arrays(np.asarray(col,float),np.asarray(row,float))
    return ((col-(camera.width-1)/2)*camera.pixel_mm,
            ((camera.height-1)/2-row)*camera.pixel_mm)

def mm_to_pixel(x,y,camera=CAM):
    x,y=np.broadcast_arrays(np.asarray(x,float),np.asarray(y,float))
    return (x/camera.pixel_mm+(camera.width-1)/2,
            (camera.height-1)/2-y/camera.pixel_mm)

def brown_offsets(x,y,camera=CAM):
    """Distorções (delta_x, delta_y) em mm, avaliadas em x,y OBSERVADOS.

    Aula de afastamento da colinearidade: sem distorções = observado - delta.
    u=x-x0, v=y-y0, r²=u²+v².
    Radial:       du=u(K1*r²+K2*r⁴+K3*r⁶), dv=v(...).
    Descentrada:  du=P1(r²+2u²)+2P2*u*v.
                  dv=P2(r²+2v²)+2P1*u*v.
    Não inclui afinidade nem refração atmosférica (sem parâmetros fornecidos).
    """
    u=np.asarray(x,float)-camera.xp_mm
    v=np.asarray(y,float)-camera.yp_mm
    u,v=np.broadcast_arrays(u,v)
    r2=u*u+v*v
    radial=camera.k1*r2+camera.k2*r2*r2+camera.k3*r2*r2*r2
    dx=u*radial+camera.p1*(r2+2*u*u)+2*camera.p2*u*v
    dy=v*radial+camera.p2*(r2+2*v*v)+2*camera.p1*u*v
    return dx,dy

def undistort_mm(xd, yd, camera=CAM, maxiter=40, tol=1e-11):
    """Corrige ponto OBSERVADO para ponto ideal: x_ideal = xd - delta(xd).

    `maxiter` e `tol` mantidos para compatibilidade com notebooks anteriores;
    não há iteração nesta direção, conforme a fórmula de correção das aulas.
    """
    xd, yd = np.broadcast_arrays(np.asarray(xd, float), np.asarray(yd, float))
    dx, dy = brown_offsets(xd, yd, camera)
    return xd - dx, yd - dy


def distort_mm(x, y, camera=CAM, maxiter=80, tol=1e-12):
    """Inverte a correção: determina o ponto observado dado o ponto ideal.

    Resolve iterativamente xd - delta(xd) = x e yd - delta(yd) = y.
    Assim a distorção é avaliada no ponto OBSERVADO, como nas aulas.
    """
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    xd, yd = x.copy(), y.copy()
    for _ in range(maxiter):
        dx, dy = brown_offsets(xd, yd, camera)
        xn, yn = x + dx, y + dy
        delta = max(float(np.max(np.abs(xn - xd))),
                    float(np.max(np.abs(yn - yd))))
        xd, yd = xn, yn
        if delta < tol:
            break
    else:
        warnings.warn('Distorção direta: não convergiu', RuntimeWarning)
    return xd, yd


def rotation_x(omega):
    """Rotação Rx segundo as aulas: senos + em (2,3), - em (3,2)."""
    c, s = np.cos(omega), np.sin(omega)
    return np.array([[1, 0, 0], [0, c, s], [0, -s, c]], dtype=float)


def rotation_y(phi):
    """Rotação Ry segundo as aulas: senos - em (1,3), + em (3,1)."""
    c, s = np.cos(phi), np.sin(phi)
    return np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]], dtype=float)


def rotation_z(kappa):
    """Rotação Rz segundo as aulas: senos + em (1,2), - em (2,1)."""
    c, s = np.cos(kappa), np.sin(kappa)
    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]], dtype=float)


def rotation_matrix(omega, phi, kappa):
    """M = Rz(kappa) @ Ry(phi) @ Rx(omega), sinais das aulas.

    Com as equações de colinearidade do professor, usar `mode='direct'`
    para obter q = M @ (P-C). A transposta permanece disponível para
    comparação experimental, mas NÃO equivale ao antigo M^T do código.
    """
    return rotation_z(kappa) @ rotation_y(phi) @ rotation_x(omega)

def orientation(eop,image_id):
    r=eop.loc[image_id]
    M=rotation_matrix(r.omega,r.phi,r.kappa)
    C=r[['X0','Y0','Z0']].to_numpy(dtype=float)
    return C,M

def ground_to_pixels(eop,image_id,xyz,mode='direct',lens=True,camera=CAM):
    """Pontos terreno -> pixel. `direct`: q=M(P-C), equações das aulas.

    `transposed`: alternativa q=M.T(P-C), somente para teste de convenção.
    Cada ponto pode estar fora da imagem. Retorna (pixels Nx2, máscara N).
    """
    xyz=np.asarray(xyz,float).reshape(-1,3)
    C,M=orientation(eop,image_id)
    d=xyz-C
    if mode=='direct': q=d@M.T
    elif mode=='transposed': q=d@M
    else: raise ValueError('mode deve ser direct ou transposed')
    z=q[:,2]
    if np.any(np.isclose(z,0,atol=1e-12)): raise ValueError('Ponto próximo ao horizonte')
    x=camera.xp_mm-camera.f_mm*q[:,0]/z
    y=camera.yp_mm-camera.f_mm*q[:,1]/z
    if lens: x,y=distort_mm(x,y,camera)
    col,row=mm_to_pixel(x,y,camera)
    visible=(z<0)&(col>=0)&(col<camera.width)&(row>=0)&(row<camera.height)
    return np.column_stack((col,row)),visible

def pixel_rays(eop,image_id,col,row,mode='direct',lens=True,camera=CAM):
    """Raio fotogramétrico unitário (coordenadas de terreno)."""
    x,y=pixel_to_mm(col,row,camera)
    if lens: x,y=undistort_mm(x,y,camera)
    dc=np.stack(np.broadcast_arrays(x-camera.xp_mm,y-camera.yp_mm,
                                    -camera.f_mm*np.ones_like(x)),axis=-1)
    C,M=orientation(eop,image_id)
    if mode=='direct': dt=dc@M
    elif mode=='transposed': dt=dc@M.T
    else: raise ValueError('mode deve ser direct ou transposed')
    return dt/np.linalg.norm(dt,axis=-1,keepdims=True)

def plane_intersection(eop,image_id,col,row,z=3.0,mode='direct',lens=True):
    """Interseção de raios com a superfície idealizada Z=z."""
    C,_=orientation(eop,image_id)
    rays=pixel_rays(eop,image_id,col,row,mode,lens)
    dz=rays[...,2]
    if np.any(np.abs(dz)<1e-12): raise ValueError('Raio paralelo ao plano')
    t=(z-C[2])/dz
    if np.any(t<=0): raise ValueError('Interseção atrás da câmera; reveja modo e Z')
    return C+t[...,None]*rays

def boundary_pixels(camera=CAM,samples_per_side=60):
    """Pontos ordenados do perímetro; inclui bordas entre os quatro cantos."""
    n=samples_per_side
    if n<2: raise ValueError('samples_per_side precisa ser >= 2')
    w,h=camera.width-1,camera.height-1
    top=np.column_stack((np.linspace(0,w,n,endpoint=False),np.zeros(n)))
    right=np.column_stack((np.full(n,w),np.linspace(0,h,n,endpoint=False)))
    bottom=np.column_stack((np.linspace(w,0,n,endpoint=False),np.full(n,h)))
    left=np.column_stack((np.zeros(n),np.linspace(h,0,n,endpoint=False)))
    return np.vstack((top,right,bottom,left))

def footprint(eop,image_id,z=3.0,mode='direct',lens=True,samples=60):
    """Polígono aproximado do campo fotografado no plano Z=z."""
    from shapely.geometry import Polygon
    border=boundary_pixels(samples_per_side=samples)
    xyz=plane_intersection(eop,image_id,border[:,0],border[:,1],z,mode,lens)
    poly=Polygon(xyz[:,:2])
    if not poly.is_valid or poly.is_empty: raise ValueError(f'Pegada inválida de {image_id}')
    return poly

def angle_at_point(eop,id_a,id_b,P):
    """Ângulo (graus) entre dois raios que convergem a P (aprox.)."""
    A,_=orientation(eop,id_a)
    B,_=orientation(eop,id_b)
    a=A-np.asarray(P,float)
    b=B-np.asarray(P,float)
    return float(np.degrees(np.arccos(np.clip(a@b/(np.linalg.norm(a)*np.linalg.norm(b)),-1,1))))



# -----------------------------------------------------------------------------
# Validacao com pontos de verificacao — ferramentas independentes do notebook
# -----------------------------------------------------------------------------

def _observation_path(root=None):
    """Caminho persistente: nao sobrescrever observacoes com resultados previstos."""
    root=Path(root) if root is not None else root_from_cwd()
    return root/'outputs'/'02_orientacao_exterior'/'medidas_pontos_verificacao.csv'


def load_observations(root=None):
    """Le observacoes REAIS e valida unicidade, dominio e limites dos pixels."""
    cols=['image','point_id','col_obs','row_obs']
    path=_observation_path(root)
    if not path.exists():
        return pd.DataFrame(columns=cols)
    df=pd.read_csv(path)
    absent=set(cols)-set(df.columns)
    if absent:
        raise ValueError(f'Colunas ausentes em {path.name}: {sorted(absent)}')
    df=df[cols].copy()
    df['image']=df['image'].astype(str).str.upper()
    for c in cols[1:]:
        df[c]=pd.to_numeric(df[c],errors='coerce')
    df=df.dropna(subset=cols)
    if not (df['point_id']%1==0).all():
        raise ValueError('point_id deve ser inteiro')
    df['point_id']=df['point_id'].astype(int)
    if df.duplicated(['image','point_id']).any():
        raise ValueError('Ha medidas duplicadas para um par imagem/ponto')
    if not df['image'].isin(IMAGE_IDS).all():
        raise ValueError('Imagem nao reconhecida no CSV')
    if not df['point_id'].isin(CHECK_POINTS['id']).all():
        raise ValueError('Ponto nao reconhecido no CSV')
    valid=df['col_obs'].between(0,CAM.width-1) & df['row_obs'].between(0,CAM.height-1)
    if not valid.all():
        raise ValueError('Observacao fora dos limites do JPEG original')
    return df.sort_values(['point_id','image']).reset_index(drop=True)


def save_observation(image_id,point_id,col,row,root=None):
    """Registra coordenadas medidas no JPEG original (um par por imagem/ponto)."""
    image_id=str(image_id).upper()
    point_id=int(point_id)
    col,row=float(col),float(row)
    if image_id not in IMAGE_IDS or point_id not in CHECK_POINTS['id'].to_numpy():
        raise ValueError('Fotografia ou ponto nao reconhecido')
    if not (np.isfinite(col) and np.isfinite(row) and
            0<=col<CAM.width and 0<=row<CAM.height):
        raise ValueError('Medicao fora do quadro')
    path=_observation_path(root)
    path.parent.mkdir(parents=True,exist_ok=True)
    df=load_observations(root)
    df=df.loc[~((df['image']==image_id)&(df['point_id']==point_id))]
    one=pd.DataFrame([{'image':image_id,'point_id':point_id,
                       'col_obs':col,'row_obs':row}])
    pd.concat([df,one],ignore_index=True).to_csv(path,index=False,float_format='%.6f')
    print(f'Medicao registrada: {image_id}, ponto {point_id} = ({col:.2f}, {row:.2f}) px')
    return path


def _jpeg_path(image_id,root=None):
    image_id=str(image_id).upper()
    if image_id not in IMAGE_IDS:
        raise ValueError(f'Imagem desconhecida: {image_id}')
    root=Path(root) if root is not None else root_from_cwd()
    path=root/f'{image_id.lower()}.jpg'
    if not path.is_file():
        raise FileNotFoundError(f'JPEG nao encontrado: {path}')
    return path


def _point_prediction(eop,image_id,point_id,mode='direct'):
    match=CHECK_POINTS.loc[CHECK_POINTS['id']==int(point_id),['X','Y','Z']]
    if len(match)!=1:
        raise ValueError(f'Ponto de verificacao desconhecido: {point_id}')
    xy,inside=ground_to_pixels(eop,str(image_id).upper(),match.to_numpy(float),mode=mode)
    return xy[0],bool(inside[0])


def show_full_photo(image_id,max_size=(1600,1100),root=None,eop=None):
    """Foto reduzida para reconhecimento. Mostra previsoes de M e M^T."""
    from PIL import Image
    import matplotlib.pyplot as plt
    Image.MAX_IMAGE_PIXELS = max(Image.MAX_IMAGE_PIXELS or 0, 120_000_000)
    root=Path(root) if root is not None else root_from_cwd()
    eop=load_eop(root) if eop is None else eop
    image_id=str(image_id).upper()
    with Image.open(_jpeg_path(image_id,root)) as im:
        if im.size!=(CAM.width,CAM.height):
            raise ValueError(f'Dimensoes do JPEG {im.size} diferem do sensor')
        im.draft('RGB',max_size)
        im.thumbnail(max_size)
        small=im.convert('RGB').copy()
    fig,ax=plt.subplots(figsize=(12,8))
    ax.imshow(small,extent=(0,CAM.width,CAM.height,0))
    for mode,color,marker,label in (
        ('direct','cyan','o','M (aulas)'),
        ('transposed','magenta','+','M^T (alternativa)')):
        for p in CHECK_POINTS['id']:
            (c,l),inside=_point_prediction(eop,image_id,p,mode)
            if inside:
                options=({'facecolors':'none','edgecolors':color} if marker=='o'
                         else {'color':color})
                ax.scatter([c],[l],marker=marker,s=70,
                           label=label if p==33 else None,**options)
                ax.annotate(str(p),(c,l),color=color,fontsize=8)
    ax.set(xlim=(0,CAM.width),ylim=(CAM.height,0),
           xlabel='Coluna (px)',ylabel='Linha (px)',title=image_id)
    ax.legend()
    fig.tight_layout()
    plt.show()
    return fig


def _on_click(event,*,fig,ax,image_id,point_id,bounds,root=None):
    """Callback de selecao, conectado a show_measurement_crop."""
    if event.inaxes is not ax or event.button!=1:
        return
    toolbar=getattr(fig.canvas,'toolbar',None)
    if toolbar is not None and getattr(toolbar,'mode',''):
        print('Desative o zoom/pan antes de clicar para medir.')
        return
    if event.xdata is None or event.ydata is None:
        return
    c,l=float(event.xdata),float(event.ydata)
    left,right,top,bottom=bounds
    if not (left<=c<right and top<=l<bottom):
        return
    save_observation(image_id,point_id,c,l,root=root)
    ax.scatter([c],[l],marker='x',color='deepskyblue',s=120,linewidths=2)
    fig.canvas.draw_idle()


def show_measurement_crop(image_id,point_id,mode='direct',radius=550,
                          center=None,root=None,eop=None):
    """Recorte nativo, com previsoes e clique interativo para salvar observacao.

    Use %%matplotlib widget com ipympl no Jupyter (numa celula separada).
    `center=(col,row)` permite navegar sem aceitar a previsao como verdade.
    """
    from functools import partial
    from PIL import Image
    import matplotlib.pyplot as plt
    Image.MAX_IMAGE_PIXELS = max(Image.MAX_IMAGE_PIXELS or 0, 120_000_000)
    root=Path(root) if root is not None else root_from_cwd()
    eop=load_eop(root) if eop is None else eop
    image_id=str(image_id).upper()
    point_id=int(point_id)
    if mode not in ('direct','transposed'):
        raise ValueError('mode deve ser direct ou transposed')
    predictions={m:_point_prediction(eop,image_id,point_id,m)
                 for m in ('direct','transposed')}
    if center is None:
        (cx,cy),inside=predictions[mode]
        if not inside:
            raise ValueError('Previsao fora do JPEG; informe center=(col,linha).')
    else:
        cx,cy=map(float,center)
    if not (np.isfinite(cx) and np.isfinite(cy)):
        raise ValueError('Centro nao finito')
    radius=int(radius)
    if radius<=0:
        raise ValueError('radius deve ser positivo')
    left=max(0,int(np.floor(cx-radius)))
    right=min(CAM.width,int(np.ceil(cx+radius)))
    top=max(0,int(np.floor(cy-radius)))
    bottom=min(CAM.height,int(np.ceil(cy+radius)))
    if right<=left or bottom<=top:
        raise ValueError('Recorte vazio')
    with Image.open(_jpeg_path(image_id,root)) as im:
        if im.size!=(CAM.width,CAM.height):
            raise ValueError('Dimensoes do JPEG nao correspondem ao sensor')
        cropped=im.crop((left,top,right,bottom)).convert('RGB')
    fig,ax=plt.subplots(figsize=(10,8))
    ax.imshow(cropped,extent=(left,right,bottom,top))
    for m,color,marker,label in (
        ('direct','cyan','o','Previsto M'),
        ('transposed','magenta','+','Previsto M^T')):
        (c,l),_=predictions[m]
        if left<=c<right and top<=l<bottom:
            ax.scatter([c],[l],color=color,marker=marker,facecolors='none' if marker=='o' else color,
                       linewidths=2,s=125,label=label)
    past=load_observations(root)
    prev=past.loc[(past['image']==image_id)&(past['point_id']==point_id)]
    if not prev.empty:
        c,l=prev.iloc[0][['col_obs','row_obs']].to_numpy(float)
        if left<=c<right and top<=l<bottom:
            ax.scatter([c],[l],marker='x',color='deepskyblue',s=120,label='Observado')
    ax.set(xlim=(left,right),ylim=(bottom,top),xlabel='Coluna (px)',ylabel='Linha (px)',
           title=f'{image_id}, ponto {point_id} — clique na feicao verdadeira')
    ax.legend(loc='best')
    fig.tight_layout()
    callback=partial(_on_click,fig=fig,ax=ax,image_id=image_id,
                     point_id=point_id,bounds=(left,right,top,bottom),root=root)
    fig.canvas.mpl_connect('button_press_event',callback)
    plt.show()
    return fig


def rms(x):
    """Raiz da media dos quadrados, ignorando elementos nao finitos."""
    x=np.asarray(x,float)
    x=x[np.isfinite(x)]
    return float(np.sqrt(np.mean(x*x))) if len(x) else float('nan')
